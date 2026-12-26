#![doc = include_str!("../README.md")]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(clippy::new_without_default)]

#[cfg(feature = "alloc")]
extern crate alloc;

#[cfg(target_has_atomic = "16")]
use core::sync::atomic::AtomicU16;
#[cfg(target_has_atomic = "32")]
use core::sync::atomic::AtomicU32;
use core::{
    cell::UnsafeCell,
    convert::Infallible,
    fmt,
    hash::{BuildHasher, Hash},
    marker::PhantomData,
    mem::{self, MaybeUninit},
    ptr,
    sync::atomic::{self, AtomicPtr, AtomicU8, AtomicUsize, Ordering},
};
use equivalent::Equivalent;

#[cfg(feature = "stats")]
mod stats;
#[cfg(feature = "stats")]
#[cfg_attr(docsrs, doc(cfg(feature = "stats")))]
pub use stats::{AnyRef, CountingStatsHandler, Stats, StatsHandler};

const LOCKED_BIT: usize = 1 << 0;
const ALIVE_BIT: usize = 1 << 1;
const NEEDED_BITS: usize = 2;

const EPOCH_BITS: usize = 10;
const EPOCH_SHIFT: usize = NEEDED_BITS;
const EPOCH_MASK: usize = ((1 << EPOCH_BITS) - 1) << EPOCH_SHIFT;
const EPOCH_NEEDED_BITS: usize = NEEDED_BITS + EPOCH_BITS;

const VERSION_BITS: u32 = 8;
const VERSION_SHIFT: u32 = usize::BITS - VERSION_BITS;
const VERSION_MASK: usize = ((1usize << VERSION_BITS) - 1) << VERSION_SHIFT;
const VERSION_INCREMENT: usize = 1usize << VERSION_SHIFT;

#[cfg(feature = "rapidhash")]
type DefaultBuildHasher = core::hash::BuildHasherDefault<rapidhash::fast::RapidHasher<'static>>;
#[cfg(all(not(feature = "rapidhash"), feature = "std"))]
type DefaultBuildHasher = std::hash::RandomState;
#[cfg(all(not(feature = "rapidhash"), not(feature = "std")))]
type DefaultBuildHasher = core::hash::BuildHasherDefault<NoDefaultHasher>;

#[cfg(all(not(feature = "rapidhash"), not(feature = "std")))]
#[doc(hidden)]
pub enum NoDefaultHasher {}

/// Configuration trait for [`Cache`].
///
/// This trait allows customizing cache behavior through compile-time configuration.
pub trait CacheConfig {
    /// Whether to track statistics for cache performance.
    ///
    /// When enabled, the cache tracks hit and miss counts for each key, allowing
    /// monitoring of cache performance.
    ///
    /// Only enabled when the `stats` feature is also enabled.
    ///
    /// Defaults to `true`.
    const STATS: bool = true;

    /// Whether to track epochs for cheap invalidation via [`Cache::clear`].
    ///
    /// When enabled, the cache tracks an epoch counter that is incremented on each call to
    /// [`Cache::clear`]. Entries are considered invalid if their epoch doesn't match the current
    /// epoch, allowing O(1) invalidation of all entries without touching each bucket.
    ///
    /// Defaults to `false`.
    const EPOCHS: bool = false;

    /// Whether reads skip the bucket lock.
    ///
    /// When enabled, reads copy the entry out with atomic loads and then check that no writer
    /// touched the bucket in the meantime (a seqlock), instead of locking the bucket. Cache hits
    /// then never write to shared memory, which avoids a locked instruction on every hit and
    /// cache-line contention between readers, at the cost of copying the entry on each read.
    ///
    /// Enabling this requires an `unsafe` acknowledgement; see [`LockFreeReads::enabled`].
    ///
    /// Defaults to [`LockFreeReads::DISABLED`].
    const LOCK_FREE_READS: LockFreeReads = LockFreeReads::DISABLED;
}

/// Opt-in token for [`CacheConfig::LOCK_FREE_READS`].
#[derive(Clone, Copy, Debug)]
pub struct LockFreeReads(bool);

impl LockFreeReads {
    /// Reads lock the bucket.
    pub const DISABLED: Self = Self(false);

    /// Reads copy entries out of the bucket without locking it.
    ///
    /// # Safety
    ///
    /// The cache's key and value types `K` and `V` must:
    /// - be valid to duplicate with a bitwise copy, as if they were [`Copy`]. Reads return such
    ///   copies without calling [`Clone::clone`];
    /// - not contain uninitialized bytes, and neither may `(K, V)`, including padding.
    ///
    /// Using this with types that need [`Drop`] fails to compile.
    pub const unsafe fn enabled() -> Self {
        Self(true)
    }
}

/// Default cache configuration.
pub struct DefaultCacheConfig(());
impl CacheConfig for DefaultCacheConfig {}

/// A concurrent, fixed-size, set-associative cache.
///
/// This cache maps keys to values using a fixed number of buckets. Each key hashes to exactly
/// one bucket, and collisions are resolved by eviction (the new value replaces the old one).
///
/// # Thread Safety
///
/// The cache is safe to share across threads (`Send + Sync`). All operations use atomic
/// instructions and never block, making it suitable for high-contention scenarios.
///
/// # Limitations
///
/// - **Eviction on collision**: When two keys hash to the same bucket, the older entry is evicted.
/// - **No iteration**: Individual entries cannot be enumerated.
///
/// # Type Parameters
///
/// - `K`: The key type. Must implement [`Hash`] + [`Eq`].
/// - `V`: The value type. Must implement [`Clone`].
/// - `S`: The hash builder type. Must implement [`BuildHasher`]. Defaults to [`RandomState`] or
///   [`rapidhash`] if the `rapidhash` feature is enabled.
///
/// # Example
///
/// ```
/// use fixed_cache::Cache;
///
/// let cache: Cache<u64, u64> = Cache::new(256, Default::default());
///
/// // Insert a value
/// cache.insert(42, 100);
/// assert_eq!(cache.get(&42), Some(100));
///
/// // Get or compute a value
/// let value = cache.get_or_insert_with(123, |&k| k * 2);
/// assert_eq!(value, 246);
/// ```
///
/// [`Hash`]: std::hash::Hash
/// [`Eq`]: std::cmp::Eq
/// [`Clone`]: std::clone::Clone
/// [`Drop`]: std::ops::Drop
/// [`BuildHasher`]: std::hash::BuildHasher
/// [`RandomState`]: std::hash::RandomState
/// [`rapidhash`]: https://crates.io/crates/rapidhash
pub struct Cache<K, V, S = DefaultBuildHasher, C: CacheConfig = DefaultCacheConfig> {
    entries: *const [Bucket<(K, V)>],
    build_hasher: S,
    #[cfg(feature = "stats")]
    stats: Option<Stats<K, V>>,
    #[cfg(feature = "alloc")]
    drop: bool,
    epoch: AtomicUsize,
    _config: PhantomData<C>,
}

impl<K, V, S, C: CacheConfig> fmt::Debug for Cache<K, V, S, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Cache").finish_non_exhaustive()
    }
}

// SAFETY: `Cache` is safe to share across threads because `Bucket` uses atomic operations.
unsafe impl<K: Send, V: Send, S: Send, C: CacheConfig + Send> Send for Cache<K, V, S, C> {}
unsafe impl<K: Send, V: Send, S: Sync, C: CacheConfig + Sync> Sync for Cache<K, V, S, C> {}

impl<K, V, S, C> Cache<K, V, S, C>
where
    K: Hash + Eq,
    S: BuildHasher,
    C: CacheConfig,
{
    const NEEDS_DROP: bool = Bucket::<(K, V)>::NEEDS_DROP;
    const LOCK_FREE_READS: bool = {
        let enabled = C::LOCK_FREE_READS.0;
        assert!(
            !enabled || !Self::NEEDS_DROP,
            "lock-free reads require types that don't need drop"
        );
        enabled
    };

    /// Create a new cache with the specified number of entries and hasher.
    ///
    /// Dynamically allocates memory for the cache entries.
    ///
    /// # Panics
    ///
    /// Panics if `num`:
    /// - is not a power of two.
    /// - isn't at least 4.
    // See len_assertion for why.
    #[cfg(feature = "alloc")]
    #[cfg_attr(docsrs, doc(cfg(feature = "alloc")))]
    pub fn new(num: usize, build_hasher: S) -> Self {
        Self::len_assertion(num);
        let layout = alloc::alloc::Layout::array::<Bucket<(K, V)>>(num).unwrap();
        let ptr = unsafe { alloc::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            alloc::alloc::handle_alloc_error(layout);
        }
        let entries = ptr::slice_from_raw_parts(ptr.cast::<Bucket<(K, V)>>(), num);
        Self::new_inner(entries, build_hasher, true)
    }

    /// Creates a new cache with the specified entries and hasher.
    ///
    /// # Panics
    ///
    /// See [`new`](Self::new).
    #[inline]
    pub const fn new_static(entries: &'static [Bucket<(K, V)>], build_hasher: S) -> Self {
        Self::len_assertion(entries.len());
        Self::new_inner(entries, build_hasher, false)
    }

    /// Sets the cache's statistics.
    ///
    /// Can only be called when [`CacheConfig::STATS`] is `true`.
    #[cfg(feature = "stats")]
    #[inline]
    pub fn with_stats(mut self, stats: Option<Stats<K, V>>) -> Self {
        self.set_stats(stats);
        self
    }

    /// Sets the cache's statistics.
    ///
    /// Can only be called when [`CacheConfig::STATS`] is `true`.
    #[cfg(feature = "stats")]
    #[inline]
    pub fn set_stats(&mut self, stats: Option<Stats<K, V>>) {
        const { assert!(C::STATS, "can only set stats when C::STATS is true") }
        self.stats = stats;
    }

    #[inline]
    const fn new_inner(entries: *const [Bucket<(K, V)>], build_hasher: S, drop: bool) -> Self {
        let _ = drop;
        Self {
            entries,
            build_hasher,
            #[cfg(feature = "stats")]
            stats: None,
            #[cfg(feature = "alloc")]
            drop,
            epoch: AtomicUsize::new(0),
            _config: PhantomData,
        }
    }

    #[inline]
    const fn len_assertion(len: usize) {
        // We need `RESERVED_BITS` bits to store metadata for each entry.
        // Since we calculate the tag mask based on the index mask, and the index mask is (len - 1),
        // we assert that the length's bottom `RESERVED_BITS` bits are zero.
        let reserved = if C::EPOCHS { EPOCH_NEEDED_BITS } else { NEEDED_BITS };
        assert!(len.is_power_of_two(), "length must be a power of two");
        assert!((len & ((1 << reserved) - 1)) == 0, "len must have its bottom N bits set to zero");
    }

    #[inline]
    const fn index_mask(&self) -> usize {
        let n = self.capacity();
        unsafe { core::hint::assert_unchecked(n.is_power_of_two()) };
        n - 1
    }

    #[inline]
    const fn tag_mask(&self) -> usize {
        !self.index_mask()
    }

    /// Returns the current epoch of the cache.
    ///
    /// Only meaningful when [`CacheConfig::EPOCHS`] is `true`.
    #[inline]
    fn epoch(&self) -> usize {
        self.epoch.load(Ordering::Relaxed)
    }

    /// Clears the cache by invalidating all entries.
    ///
    /// This is O(1): it simply increments an epoch counter. On epoch wraparound, falls back to
    /// [`clear_slow`](Self::clear_slow).
    ///
    /// Can only be called when [`CacheConfig::EPOCHS`] is `true`.
    #[inline]
    pub fn clear(&self) {
        const EPOCH_MAX: usize = (1 << EPOCH_BITS) - 1;
        const { assert!(C::EPOCHS, "can only .clear() when C::EPOCHS is true") }
        let prev = self.epoch.fetch_add(1, Ordering::Release);
        // Tags store only the low EPOCH_BITS of the epoch, clear the cache on every low-bit wrap.
        if (prev & EPOCH_MAX) == EPOCH_MAX {
            self.clear_slow();
        }
    }

    /// Clears the cache by invalidating all buckets.
    ///
    /// This is O(N) where N is the number of buckets. Prefer [`clear`](Self::clear) when
    /// [`CacheConfig::EPOCHS`] is `true`.
    ///
    /// # Safety
    ///
    /// This method is safe but may race with concurrent operations. Callers should ensure
    /// no other threads are accessing the cache during this operation.
    #[inline(never)]
    pub fn clear_slow(&self) {
        // SAFETY: Callers ensure no other threads are accessing the cache.
        unsafe {
            for entry in &*self.entries {
                let is_alive = Self::NEEDS_DROP && entry.is_alive();
                // Store before dropping to avoid double-dropping if dropping panics.
                entry.tag.store(0, Ordering::Relaxed);
                if is_alive {
                    (*entry.data.get()).assume_init_drop();
                }
            }
        };
    }

    /// Returns the hash builder used by this cache.
    #[inline]
    pub const fn hasher(&self) -> &S {
        &self.build_hasher
    }

    /// Returns the number of entries in this cache.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the statistics of this cache.
    #[cfg(feature = "stats")]
    pub const fn stats(&self) -> Option<&Stats<K, V>> {
        self.stats.as_ref()
    }
}

impl<K, V, S, C> Cache<K, V, S, C>
where
    K: Hash + Eq,
    V: Clone,
    S: BuildHasher,
    C: CacheConfig,
{
    /// Get an entry from the cache.
    pub fn get<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> Option<V> {
        let (bucket, tag) = self.calc(key);
        self.get_inner(key, bucket, tag)
    }

    #[inline]
    fn get_inner<Q: ?Sized + Hash + Equivalent<K>>(
        &self,
        key: &Q,
        bucket: &Bucket<(K, V)>,
        tag: usize,
    ) -> Option<V> {
        if Self::LOCK_FREE_READS {
            let seq = bucket.tag.load(Ordering::Acquire);
            if seq & !VERSION_MASK == tag {
                // SAFETY: Racy reads are atomic; the copy is only used if no writer intervened.
                let data = unsafe { atomic_load(bucket.data.get().cast::<(K, V)>()) };
                atomic::fence(Ordering::Acquire);
                if bucket.tag.load(Ordering::Relaxed) == seq {
                    // SAFETY: The tag did not change, so the copy is a complete entry.
                    let (ck, v) = unsafe { data.assume_init() };
                    if key.equivalent(&ck) {
                        #[cfg(feature = "stats")]
                        if C::STATS
                            && let Some(stats) = &self.stats
                        {
                            stats.record_hit(&ck, &v);
                        }
                        return Some(v);
                    }
                }
            }
        } else if let Some(prev) = bucket.try_lock_ret(Some(tag), false) {
            // SAFETY: We hold the lock and bucket is alive, so we have exclusive access.
            let (ck, v) = unsafe { (*bucket.data.get()).assume_init_ref() };
            if key.equivalent(ck) {
                #[cfg(feature = "stats")]
                if C::STATS
                    && let Some(stats) = &self.stats
                {
                    stats.record_hit(ck, v);
                }
                let v = v.clone();
                bucket.unlock(prev);
                return Some(v);
            }
            bucket.unlock(prev);
        }
        #[cfg(feature = "stats")]
        if C::STATS
            && let Some(stats) = &self.stats
        {
            stats.record_miss(AnyRef::new(&key));
        }
        None
    }

    /// Insert an entry into the cache.
    pub fn insert(&self, key: K, value: V) {
        let (bucket, tag) = self.calc(&key);
        self.insert_inner(bucket, tag, || (key, value));
    }

    /// Remove an entry from the cache.
    ///
    /// Returns the value if the key was present in the cache.
    pub fn remove<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> Option<V> {
        let (bucket, tag) = self.calc(key);
        if let Some(prev) = bucket.try_lock_ret(Some(tag), Self::LOCK_FREE_READS) {
            let data = bucket.data.get();
            // SAFETY: We hold the lock and bucket is alive. Lock-free readers only read.
            let (ck, v) = unsafe { (*data).assume_init_ref() };
            if key.equivalent(ck) {
                #[cfg(feature = "stats")]
                if C::STATS
                    && let Some(stats) = &self.stats
                {
                    stats.record_remove(ck, v);
                }
                if !Self::NEEDS_DROP {
                    let v = v.clone();
                    bucket.unlock(if Self::LOCK_FREE_READS { next_version(prev) } else { 0 });
                    return Some(v);
                }
                // SAFETY: We hold the lock, so we have exclusive access.
                let (k, v) = unsafe { (*data).assume_init_read() };
                bucket.unlock(0);
                drop(k);
                return Some(v);
            }
            bucket.unlock(prev & !LOCKED_BIT);
        }
        None
    }

    #[inline]
    fn insert_inner(
        &self,
        bucket: &Bucket<(K, V)>,
        tag: usize,
        make_entry: impl FnOnce() -> (K, V),
    ) {
        #[inline(always)]
        unsafe fn do_write<T>(ptr: *mut T, f: impl FnOnce() -> T) {
            // This function is translated as:
            // - allocate space for a T on the stack
            // - call f() with the return value being put onto this stack space
            // - memcpy from the stack to the heap
            //
            // Ideally we want LLVM to always realize that doing a stack
            // allocation is unnecessary and optimize the code so it writes
            // directly into the heap instead. It seems we get it to realize
            // this most consistently if we put this critical line into it's
            // own function instead of inlining it into the surrounding code.
            unsafe { ptr::write(ptr, f()) };
        }

        let Some(prev_tag) = bucket.try_lock_ret(None, false) else {
            return;
        };

        if Self::LOCK_FREE_READS {
            // Publish the lock before any data write is visible to readers.
            atomic::fence(Ordering::Release);
            let entry = make_entry();
            // SAFETY: We hold the lock; concurrent readers only use atomic loads.
            unsafe {
                #[cfg(feature = "stats")]
                if C::STATS
                    && let Some(stats) = &self.stats
                {
                    let is_alive = prev_tag & ALIVE_BIT != 0;
                    let old = &*bucket.data.get().cast::<(K, V)>();
                    stats.record_insert(&entry.0, &entry.1, is_alive.then_some((&old.0, &old.1)));
                }
                atomic_store(bucket.data.get().cast::<(K, V)>(), &entry);
            }
            mem::forget(entry);
            bucket.unlock(tag | (next_version(prev_tag) & VERSION_MASK));
            return;
        }

        // SAFETY: We hold the lock, so we have exclusive access.
        unsafe {
            let is_alive = (prev_tag & !LOCKED_BIT) != 0;
            let data = bucket.data.get().cast::<(K, V)>();

            #[cfg(feature = "stats")]
            if C::STATS
                && let Some(stats) = &self.stats
            {
                if is_alive {
                    let (old_key, old_value) = ptr::replace(data, make_entry());
                    stats.record_insert(&(*data).0, &(*data).1, Some((&old_key, &old_value)));
                } else {
                    do_write(data, make_entry);
                    stats.record_insert(&(*data).0, &(*data).1, None);
                }
            } else {
                if Self::NEEDS_DROP && is_alive {
                    ptr::drop_in_place(data);
                }
                do_write(data, make_entry);
            }
            #[cfg(not(feature = "stats"))]
            {
                if Self::NEEDS_DROP && is_alive {
                    ptr::drop_in_place(data);
                }
                do_write(data, make_entry);
            }
        }
        bucket.unlock(tag);
    }

    /// Gets a value from the cache, or inserts one computed by `f` if not present.
    ///
    /// If the key is found in the cache, returns a clone of the cached value.
    /// Otherwise, calls `f` to compute the value, attempts to insert it, and returns it.
    #[inline]
    pub fn get_or_insert_with<F>(&self, key: K, f: F) -> V
    where
        F: FnOnce(&K) -> V,
    {
        let Ok(v) = self.get_or_try_insert_with(key, |key| Ok::<_, Infallible>(f(key)));
        v
    }

    /// Gets a value from the cache, or inserts one computed by `f` if not present.
    ///
    /// If the key is found in the cache, returns a clone of the cached value.
    /// Otherwise, calls `f` to compute the value, attempts to insert it, and returns it.
    ///
    /// This is the same as [`get_or_insert_with`], but takes a reference to the key, and a function
    /// to get the key reference to an owned key.
    ///
    /// [`get_or_insert_with`]: Self::get_or_insert_with
    #[inline]
    pub fn get_or_insert_with_ref<'a, Q, F, Cvt>(&self, key: &'a Q, f: F, cvt: Cvt) -> V
    where
        Q: ?Sized + Hash + Equivalent<K>,
        F: FnOnce(&'a Q) -> V,
        Cvt: FnOnce(&'a Q) -> K,
    {
        let Ok(v) = self.get_or_try_insert_with_ref(key, |key| Ok::<_, Infallible>(f(key)), cvt);
        v
    }

    /// Gets a value from the cache, or attempts to insert one computed by `f` if not present.
    ///
    /// If the key is found in the cache, returns `Ok` with a clone of the cached value.
    /// Otherwise, calls `f` to compute the value. If `f` returns `Ok`, attempts to insert
    /// the value and returns it. If `f` returns `Err`, the error is propagated.
    #[inline]
    pub fn get_or_try_insert_with<F, E>(&self, key: K, f: F) -> Result<V, E>
    where
        F: FnOnce(&K) -> Result<V, E>,
    {
        let mut key = mem::ManuallyDrop::new(key);
        let mut read = false;
        let r = self.get_or_try_insert_with_ref(&*key, f, |k| {
            read = true;
            unsafe { ptr::read(k) }
        });
        if !read {
            unsafe { mem::ManuallyDrop::drop(&mut key) }
        }
        r
    }

    /// Gets a value from the cache, or attempts to insert one computed by `f` if not present.
    ///
    /// If the key is found in the cache, returns `Ok` with a clone of the cached value.
    /// Otherwise, calls `f` to compute the value. If `f` returns `Ok`, attempts to insert
    /// the value and returns it. If `f` returns `Err`, the error is propagated.
    ///
    /// This is the same as [`Self::get_or_try_insert_with`], but takes a reference to the key, and
    /// a function to get the key reference to an owned key.
    #[inline]
    pub fn get_or_try_insert_with_ref<'a, Q, F, Cvt, E>(
        &self,
        key: &'a Q,
        f: F,
        cvt: Cvt,
    ) -> Result<V, E>
    where
        Q: ?Sized + Hash + Equivalent<K>,
        F: FnOnce(&'a Q) -> Result<V, E>,
        Cvt: FnOnce(&'a Q) -> K,
    {
        let (bucket, tag) = self.calc(key);
        if let Some(v) = self.get_inner(key, bucket, tag) {
            return Ok(v);
        }
        let value = f(key)?;
        self.insert_inner(bucket, tag, || (cvt(key), value.clone()));
        Ok(value)
    }

    #[inline]
    fn calc<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> (&Bucket<(K, V)>, usize) {
        let hash = self.hash_key(key);
        // SAFETY: index is masked to be within bounds.
        let bucket = unsafe { (&*self.entries).get_unchecked(hash & self.index_mask()) };
        let mut tag = hash & self.tag_mask();
        if Self::LOCK_FREE_READS {
            tag = (tag & !VERSION_MASK) | ALIVE_BIT;
        } else if Self::NEEDS_DROP {
            tag |= ALIVE_BIT;
        }
        if C::EPOCHS {
            tag = (tag & !EPOCH_MASK) | ((self.epoch() << EPOCH_SHIFT) & EPOCH_MASK);
        }
        (bucket, tag)
    }

    #[inline]
    fn hash_key<Q: ?Sized + Hash + Equivalent<K>>(&self, key: &Q) -> usize {
        let hash = self.build_hasher.hash_one(key);

        if cfg!(target_pointer_width = "32") {
            ((hash >> 32) as usize) ^ (hash as usize)
        } else {
            hash as usize
        }
    }
}

impl<K, V, S, C: CacheConfig> Drop for Cache<K, V, S, C> {
    fn drop(&mut self) {
        #[cfg(feature = "alloc")]
        if self.drop {
            // SAFETY: `Drop` has exclusive access.
            drop(unsafe { alloc::boxed::Box::from_raw(self.entries.cast_mut()) });
        }
    }
}

/// A single cache bucket that holds one key-value pair.
///
/// Buckets are aligned to 128 bytes to avoid false sharing between cache lines.
/// Each bucket contains an atomic tag for lock-free synchronization and uninitialized
/// storage for the data.
///
/// This type is public to allow use with the [`static_cache!`] macro for compile-time
/// cache initialization. You typically don't need to interact with it directly.
#[repr(C, align(128))]
#[doc(hidden)]
pub struct Bucket<T> {
    tag: AtomicUsize,
    data: UnsafeCell<MaybeUninit<T>>,
}

impl<T> Bucket<T> {
    const NEEDS_DROP: bool = mem::needs_drop::<T>();

    /// Creates a new zeroed bucket.
    #[inline]
    pub const fn new() -> Self {
        Self { tag: AtomicUsize::new(0), data: UnsafeCell::new(MaybeUninit::zeroed()) }
    }

    #[inline]
    fn try_lock_ret(&self, expected: Option<usize>, mask_version: bool) -> Option<usize> {
        let state = self.tag.load(Ordering::Relaxed);
        if let Some(expected) = expected {
            let matches =
                if mask_version { state & !VERSION_MASK == expected } else { state == expected };
            if !matches {
                return None;
            }
        } else if state & LOCKED_BIT != 0 {
            return None;
        }
        self.tag
            .compare_exchange(state, state | LOCKED_BIT, Ordering::Acquire, Ordering::Relaxed)
            .ok()
    }

    #[inline]
    fn is_alive(&self) -> bool {
        self.tag.load(Ordering::Relaxed) & ALIVE_BIT != 0
    }

    #[inline]
    fn unlock(&self, tag: usize) {
        self.tag.store(tag, Ordering::Release);
    }
}

// SAFETY: `Bucket` is a specialized `Mutex<T>` that never blocks.
unsafe impl<T: Send> Send for Bucket<T> {}
unsafe impl<T: Send> Sync for Bucket<T> {}

impl<T> Drop for Bucket<T> {
    fn drop(&mut self) {
        if Self::NEEDS_DROP && self.is_alive() {
            // SAFETY: `Drop` has exclusive access.
            unsafe { self.data.get_mut().assume_init_drop() };
        }
    }
}

#[inline(always)]
const fn next_version(state: usize) -> usize {
    state.wrapping_add(VERSION_INCREMENT) & VERSION_MASK
}

/// Copies a `T` out of `src` using relaxed atomic loads.
///
/// # Safety
///
/// `src` must be aligned to `align_of::<usize>()` (guaranteed for `Bucket::data`, which follows
/// `tag: AtomicUsize` inside a 128-byte-aligned `#[repr(C)]` struct).
#[inline(always)]
unsafe fn atomic_load<T>(src: *const T) -> MaybeUninit<T> {
    let mut dst = MaybeUninit::<T>::uninit();
    let (s, d) = (src.cast::<u8>(), dst.as_mut_ptr().cast::<u8>());
    let w = mem::size_of::<usize>();
    let size = mem::size_of::<T>();
    let mut i = 0;
    unsafe {
        while i + w <= size {
            // `AtomicPtr` preserves provenance if `T` contains pointers.
            let x = AtomicPtr::<u8>::from_ptr(s.add(i).cast_mut().cast()).load(Ordering::Relaxed);
            d.add(i).cast::<*mut u8>().write_unaligned(x);
            i += w;
        }
        #[cfg(target_has_atomic = "32")]
        if i + 4 <= size {
            let x = AtomicU32::from_ptr(s.add(i).cast_mut().cast()).load(Ordering::Relaxed);
            d.add(i).cast::<u32>().write_unaligned(x);
            i += 4;
        }
        #[cfg(target_has_atomic = "16")]
        if i + 2 <= size {
            let x = AtomicU16::from_ptr(s.add(i).cast_mut().cast()).load(Ordering::Relaxed);
            d.add(i).cast::<u16>().write_unaligned(x);
            i += 2;
        }
        while i < size {
            *d.add(i) = AtomicU8::from_ptr(s.add(i).cast_mut()).load(Ordering::Relaxed);
            i += 1;
        }
    }
    dst
}

/// Copies `src` into `dst` using relaxed atomic stores.
///
/// # Safety
///
/// `dst` must be aligned to `align_of::<usize>()` (guaranteed for `Bucket::data`, which follows
/// `tag: AtomicUsize` inside a 128-byte-aligned `#[repr(C)]` struct).
#[inline(always)]
unsafe fn atomic_store<T>(dst: *mut T, src: &T) {
    let (s, d) = ((src as *const T).cast::<u8>(), dst.cast::<u8>());
    let w = mem::size_of::<usize>();
    let size = mem::size_of::<T>();
    let mut i = 0;
    unsafe {
        while i + w <= size {
            let x = s.add(i).cast::<*mut u8>().read_unaligned();
            AtomicPtr::from_ptr(d.add(i).cast()).store(x, Ordering::Relaxed);
            i += w;
        }
        #[cfg(target_has_atomic = "32")]
        if i + 4 <= size {
            let x = s.add(i).cast::<u32>().read_unaligned();
            AtomicU32::from_ptr(d.add(i).cast()).store(x, Ordering::Relaxed);
            i += 4;
        }
        #[cfg(target_has_atomic = "16")]
        if i + 2 <= size {
            let x = s.add(i).cast::<u16>().read_unaligned();
            AtomicU16::from_ptr(d.add(i).cast()).store(x, Ordering::Relaxed);
            i += 2;
        }
        while i < size {
            AtomicU8::from_ptr(d.add(i)).store(*s.add(i), Ordering::Relaxed);
            i += 1;
        }
    }
}

/// Declares a static cache with the given name, key type, value type, and size.
///
/// The size must be a power of two.
///
/// # Example
///
/// ```
/// # #[cfg(feature = "rapidhash")] {
/// use fixed_cache::{Cache, static_cache};
///
/// type BuildHasher = std::hash::BuildHasherDefault<rapidhash::fast::RapidHasher<'static>>;
///
/// static MY_CACHE: Cache<u64, &'static str, BuildHasher> =
///     static_cache!(u64, &'static str, 1024, BuildHasher::new());
///
/// let value = MY_CACHE.get_or_insert_with(42, |_k| "hi");
/// assert_eq!(value, "hi");
///
/// let new_value = MY_CACHE.get_or_insert_with(42, |_k| "not hi");
/// assert_eq!(new_value, "hi");
/// # }
/// ```
#[macro_export]
macro_rules! static_cache {
    ($K:ty, $V:ty, $size:expr) => {
        $crate::static_cache!($K, $V, $size, Default::default())
    };
    ($K:ty, $V:ty, $size:expr, $hasher:expr) => {{
        static ENTRIES: [$crate::Bucket<($K, $V)>; $size] =
            [const { $crate::Bucket::new() }; $size];
        $crate::Cache::new_static(&ENTRIES, $hasher)
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc, thread};

    const fn iters(n: usize) -> usize {
        if cfg!(miri) { n / 10 } else { n }
    }

    type BH = std::hash::BuildHasherDefault<rapidhash::fast::RapidHasher<'static>>;
    type Cache<K, V> = super::Cache<K, V, BH>;

    struct EpochConfig;
    impl CacheConfig for EpochConfig {
        const EPOCHS: bool = true;
    }
    type EpochCache<K, V> = super::Cache<K, V, BH, EpochConfig>;

    struct NoStatsConfig;
    impl CacheConfig for NoStatsConfig {
        const STATS: bool = false;
    }
    type NoStatsCache<K, V> = super::Cache<K, V, BH, NoStatsConfig>;

    struct LockFreeConfig;
    impl CacheConfig for LockFreeConfig {
        // SAFETY: Only used with plain integer types.
        const LOCK_FREE_READS: LockFreeReads = unsafe { LockFreeReads::enabled() };
    }
    type LockFreeCache<K, V> = super::Cache<K, V, BH, LockFreeConfig>;

    fn new_cache<K: Hash + Eq, V: Clone>(size: usize) -> Cache<K, V> {
        Cache::new(size, Default::default())
    }

    type Drops = Rc<Cell<usize>>;

    fn drops() -> Drops {
        Rc::new(Cell::new(0))
    }

    #[derive(Clone)]
    struct DropKey {
        id: u64,
        drops: Drops,
    }

    impl DropKey {
        fn new(id: u64, drops: &Drops) -> Self {
            Self { id, drops: drops.clone() }
        }
    }

    impl Hash for DropKey {
        fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
            self.id.hash(state);
        }
    }

    impl PartialEq for DropKey {
        fn eq(&self, other: &Self) -> bool {
            self.id == other.id
        }
    }

    impl Eq for DropKey {}

    impl Drop for DropKey {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[derive(Clone)]
    struct DropValue {
        #[allow(dead_code)]
        value: u64,
        drops: Drops,
    }

    impl DropValue {
        fn new(value: u64, drops: &Drops) -> Self {
            Self { value, drops: drops.clone() }
        }
    }

    impl Drop for DropValue {
        fn drop(&mut self) {
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn basic_get_or_insert() {
        let cache = new_cache(1024);

        let mut computed = false;
        let value = cache.get_or_insert_with(42, |&k| {
            computed = true;
            k * 2
        });
        assert!(computed);
        assert_eq!(value, 84);

        computed = false;
        let value = cache.get_or_insert_with(42, |&k| {
            computed = true;
            k * 2
        });
        assert!(!computed);
        assert_eq!(value, 84);
    }

    #[test]
    fn different_keys() {
        let cache: Cache<String, usize> = new_cache(1024);

        let v1 = cache.get_or_insert_with("hello".to_string(), |s| s.len());
        let v2 = cache.get_or_insert_with("world!".to_string(), |s| s.len());

        assert_eq!(v1, 5);
        assert_eq!(v2, 6);
    }

    #[test]
    fn new_dynamic_allocation() {
        let cache: Cache<u32, u32> = new_cache(64);
        assert_eq!(cache.capacity(), 64);

        cache.insert(1, 100);
        assert_eq!(cache.get(&1), Some(100));
    }

    #[test]
    fn get_miss() {
        let cache = new_cache::<u64, u64>(64);
        assert_eq!(cache.get(&999), None);
    }

    #[test]
    fn insert_and_get() {
        let cache: Cache<u64, String> = new_cache(64);

        cache.insert(1, "one".to_string());
        cache.insert(2, "two".to_string());
        cache.insert(3, "three".to_string());

        assert_eq!(cache.get(&1), Some("one".to_string()));
        assert_eq!(cache.get(&2), Some("two".to_string()));
        assert_eq!(cache.get(&3), Some("three".to_string()));
        assert_eq!(cache.get(&4), None);
    }

    #[test]
    fn insert_twice() {
        let cache = new_cache(64);

        cache.insert(42, 1);
        assert_eq!(cache.get(&42), Some(1));

        cache.insert(42, 2);
        let v = cache.get(&42);
        assert!(v == Some(1) || v == Some(2));
    }

    #[test]
    fn remove_existing() {
        let cache: Cache<u64, String> = new_cache(64);

        cache.insert(1, "one".to_string());
        assert_eq!(cache.get(&1), Some("one".to_string()));

        let removed = cache.remove(&1);
        assert_eq!(removed, Some("one".to_string()));
        assert_eq!(cache.get(&1), None);
    }

    #[test]
    fn remove_nonexistent() {
        let cache = new_cache::<u64, u64>(64);
        assert_eq!(cache.remove(&999), None);
    }

    #[test]
    fn get_or_insert_with_ref() {
        let cache: Cache<String, usize> = new_cache(64);

        let key = "hello";
        let value = cache.get_or_insert_with_ref(key, |s| s.len(), |s| s.to_string());
        assert_eq!(value, 5);

        let value2 = cache.get_or_insert_with_ref(key, |_| 999, |s| s.to_string());
        assert_eq!(value2, 5);
    }

    #[test]
    fn get_or_insert_with_ref_different_keys() {
        let cache: Cache<String, usize> = new_cache(1024);

        let v1 = cache.get_or_insert_with_ref("foo", |s| s.len(), |s| s.to_string());
        let v2 = cache.get_or_insert_with_ref("barbaz", |s| s.len(), |s| s.to_string());

        assert_eq!(v1, 3);
        assert_eq!(v2, 6);
    }

    #[test]
    fn capacity() {
        let cache = new_cache::<u64, u64>(256);
        assert_eq!(cache.capacity(), 256);

        let cache2 = new_cache::<u64, u64>(128);
        assert_eq!(cache2.capacity(), 128);
    }

    #[test]
    fn hasher() {
        let cache = new_cache::<u64, u64>(64);
        let _ = cache.hasher();
    }

    #[test]
    fn debug_impl() {
        let cache = new_cache::<u64, u64>(64);
        let debug_str = format!("{:?}", cache);
        assert!(debug_str.contains("Cache"));
    }

    #[test]
    fn bucket_new() {
        let bucket: Bucket<(u64, u64)> = Bucket::new();
        assert_eq!(bucket.tag.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn many_entries() {
        let cache: Cache<u64, u64> = new_cache(1024);
        let n = iters(500);

        for i in 0..n as u64 {
            cache.insert(i, i * 2);
        }

        let mut hits = 0;
        for i in 0..n as u64 {
            if cache.get(&i) == Some(i * 2) {
                hits += 1;
            }
        }
        assert!(hits > 0);
    }

    #[test]
    fn string_keys() {
        let cache: Cache<String, i32> = new_cache(1024);

        cache.insert("alpha".to_string(), 1);
        cache.insert("beta".to_string(), 2);
        cache.insert("gamma".to_string(), 3);

        assert_eq!(cache.get("alpha"), Some(1));
        assert_eq!(cache.get("beta"), Some(2));
        assert_eq!(cache.get("gamma"), Some(3));
    }

    #[test]
    fn zero_values() {
        let cache: Cache<u64, u64> = new_cache(64);

        cache.insert(0, 0);
        assert_eq!(cache.get(&0), Some(0));

        cache.insert(1, 0);
        assert_eq!(cache.get(&1), Some(0));
    }

    #[test]
    fn clone_value() {
        #[derive(Clone, PartialEq, Debug)]
        struct MyValue(u64);

        let cache: Cache<u64, MyValue> = new_cache(64);

        cache.insert(1, MyValue(123));
        let v = cache.get(&1);
        assert_eq!(v, Some(MyValue(123)));
    }

    fn run_concurrent<F>(num_threads: usize, f: F)
    where
        F: Fn(usize) + Send + Sync,
    {
        thread::scope(|s| {
            for t in 0..num_threads {
                let f = &f;
                s.spawn(move || f(t));
            }
        });
    }

    #[test]
    fn concurrent_reads() {
        let cache: Cache<u64, u64> = new_cache(1024);
        let n = iters(100);

        for i in 0..n as u64 {
            cache.insert(i, i * 10);
        }

        run_concurrent(4, |_| {
            for i in 0..n as u64 {
                let _ = cache.get(&i);
            }
        });
    }

    #[test]
    fn concurrent_writes() {
        let cache: Cache<u64, u64> = new_cache(1024);
        let n = iters(100);

        run_concurrent(4, |t| {
            for i in 0..n {
                cache.insert((t * 1000 + i) as u64, i as u64);
            }
        });
    }

    #[test]
    fn concurrent_read_write() {
        let cache: Cache<u64, u64> = new_cache(256);
        let n = iters(1000);

        run_concurrent(2, |t| {
            for i in 0..n as u64 {
                if t == 0 {
                    cache.insert(i % 100, i);
                } else {
                    let _ = cache.get(&(i % 100));
                }
            }
        });
    }

    #[test]
    fn concurrent_get_or_insert() {
        let cache: Cache<u64, u64> = new_cache(1024);
        let n = iters(100);

        run_concurrent(8, |_| {
            for i in 0..n as u64 {
                let _ = cache.get_or_insert_with(i, |&k| k * 2);
            }
        });

        for i in 0..n as u64 {
            if let Some(v) = cache.get(&i) {
                assert_eq!(v, i * 2);
            }
        }
    }

    #[test]
    #[should_panic = "power of two"]
    fn non_power_of_two() {
        let _ = new_cache::<u64, u64>(100);
    }

    #[test]
    #[should_panic = "len must have its bottom N bits set to zero"]
    fn small_cache() {
        let _ = new_cache::<u64, u64>(2);
    }

    #[test]
    fn power_of_two_sizes() {
        for shift in 2..10 {
            let size = 1 << shift;
            let cache = new_cache::<u64, u64>(size);
            assert_eq!(cache.capacity(), size);
        }
    }

    #[test]
    fn equivalent_key_lookup() {
        let cache: Cache<String, i32> = new_cache(64);

        cache.insert("hello".to_string(), 42);

        assert_eq!(cache.get("hello"), Some(42));
    }

    #[test]
    fn large_values() {
        let cache: Cache<u64, [u8; 1000]> = new_cache(64);

        let large_value = [42u8; 1000];
        cache.insert(1, large_value);

        assert_eq!(cache.get(&1), Some(large_value));
    }

    #[test]
    fn send_sync() {
        fn assert_send<T: Send>() {}
        fn assert_sync<T: Sync>() {}

        assert_send::<Cache<u64, u64>>();
        assert_sync::<Cache<u64, u64>>();
        assert_send::<Bucket<(u64, u64)>>();
        assert_sync::<Bucket<(u64, u64)>>();
    }

    #[test]
    fn get_or_try_insert_with_ok() {
        let cache = new_cache(1024);

        let mut computed = false;
        let result: Result<u64, &str> = cache.get_or_try_insert_with(42, |&k| {
            computed = true;
            Ok(k * 2)
        });
        assert!(computed);
        assert_eq!(result, Ok(84));

        computed = false;
        let result: Result<u64, &str> = cache.get_or_try_insert_with(42, |&k| {
            computed = true;
            Ok(k * 2)
        });
        assert!(!computed);
        assert_eq!(result, Ok(84));
    }

    #[test]
    fn get_or_try_insert_with_err() {
        let cache: Cache<u64, u64> = new_cache(1024);

        let result: Result<u64, &str> = cache.get_or_try_insert_with(42, |_| Err("failed"));
        assert_eq!(result, Err("failed"));

        assert_eq!(cache.get(&42), None);
    }

    #[test]
    fn get_or_try_insert_with_ref_ok() {
        let cache: Cache<String, usize> = new_cache(64);

        let key = "hello";
        let result: Result<usize, &str> =
            cache.get_or_try_insert_with_ref(key, |s| Ok(s.len()), |s| s.to_string());
        assert_eq!(result, Ok(5));

        let result2: Result<usize, &str> =
            cache.get_or_try_insert_with_ref(key, |_| Ok(999), |s| s.to_string());
        assert_eq!(result2, Ok(5));
    }

    #[test]
    fn get_or_try_insert_with_ref_err() {
        let cache: Cache<String, usize> = new_cache(64);

        let key = "hello";
        let result: Result<usize, &str> =
            cache.get_or_try_insert_with_ref(key, |_| Err("failed"), |s| s.to_string());
        assert_eq!(result, Err("failed"));

        assert_eq!(cache.get(key), None);
    }

    #[test]
    fn drop_on_cache_drop() {
        let drops = drops();
        {
            let cache: super::Cache<DropKey, DropValue, BH> =
                super::Cache::new(64, Default::default());
            cache.insert(DropKey::new(1, &drops), DropValue::new(100, &drops));
            cache.insert(DropKey::new(2, &drops), DropValue::new(200, &drops));
            cache.insert(DropKey::new(3, &drops), DropValue::new(300, &drops));
            assert_eq!(drops.get(), 0);
        }
        // 3 keys + 3 values = 6 drops
        assert_eq!(drops.get(), 6);
    }

    #[test]
    fn drop_on_eviction() {
        let drops = drops();
        {
            let cache: super::Cache<DropKey, DropValue, BH> =
                super::Cache::new(64, Default::default());
            cache.insert(DropKey::new(1, &drops), DropValue::new(100, &drops));
            assert_eq!(drops.get(), 0);
            // Insert same key again - should evict old entry
            cache.insert(DropKey::new(1, &drops), DropValue::new(200, &drops));
            // Old key + old value dropped = 2
            assert_eq!(drops.get(), 2);
        }
        // Cache dropped: new key + new value = 2 more
        assert_eq!(drops.get(), 4);
    }

    #[test]
    fn epoch_clear() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());

        assert_eq!(cache.epoch(), 0);

        cache.insert(1, 100);
        cache.insert(2, 200);
        assert_eq!(cache.get(&1), Some(100));
        assert_eq!(cache.get(&2), Some(200));

        cache.clear();
        assert_eq!(cache.epoch(), 1);

        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.get(&2), None);

        cache.insert(1, 101);
        assert_eq!(cache.get(&1), Some(101));

        cache.clear();
        assert_eq!(cache.epoch(), 2);
        assert_eq!(cache.get(&1), None);
    }

    #[test]
    fn epoch_wrap_around() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());

        for _ in 0..300 {
            cache.insert(42, 123);
            assert_eq!(cache.get(&42), Some(123));
            cache.clear();
            assert_eq!(cache.get(&42), None);
        }
    }

    #[test]
    fn no_stats_config() {
        let cache: NoStatsCache<u64, u64> = NoStatsCache::new(64, Default::default());

        cache.insert(1, 100);
        assert_eq!(cache.get(&1), Some(100));
        assert_eq!(cache.get(&999), None);

        cache.insert(1, 200);
        assert_eq!(cache.get(&1), Some(200));

        cache.remove(&1);
        assert_eq!(cache.get(&1), None);

        let v = cache.get_or_insert_with(42, |&k| k * 2);
        assert_eq!(v, 84);
    }

    #[test]
    fn epoch_wraparound_stays_cleared() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());

        cache.insert(42, 123);
        assert_eq!(cache.get(&42), Some(123));

        for i in 0..2048 {
            cache.clear();
            assert_eq!(cache.get(&42), None, "failed at clear #{i}");
        }
    }

    #[test]
    fn epoch_repeated_wraparound_stays_cleared() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());

        for _ in 0..1024 {
            cache.clear();
        }

        cache.insert(42, 123);
        assert_eq!(cache.get(&42), Some(123));

        for i in 0..1024 {
            cache.clear();
            assert_eq!(cache.get(&42), None, "failed at clear #{i}");
        }
    }

    #[test]
    fn remove_copy_type() {
        let cache = new_cache::<u64, u64>(64);

        cache.insert(1, 100);
        assert_eq!(cache.get(&1), Some(100));

        let removed = cache.remove(&1);
        assert_eq!(removed, Some(100));
        assert_eq!(cache.get(&1), None);

        cache.insert(1, 200);
        assert_eq!(cache.get(&1), Some(200));
    }

    #[test]
    fn remove_then_reinsert_copy() {
        let cache = new_cache::<u64, u64>(64);

        for i in 0..100u64 {
            cache.insert(1, i);
            assert_eq!(cache.get(&1), Some(i));
            assert_eq!(cache.remove(&1), Some(i));
            assert_eq!(cache.get(&1), None);
        }
    }

    #[test]
    fn epoch_with_needs_drop() {
        let cache: EpochCache<String, String> = EpochCache::new(4096, Default::default());

        cache.insert("key".to_string(), "value".to_string());
        assert_eq!(cache.get("key"), Some("value".to_string()));

        cache.clear();
        assert_eq!(cache.get("key"), None);

        cache.insert("key".to_string(), "value2".to_string());
        assert_eq!(cache.get("key"), Some("value2".to_string()));
    }

    #[test]
    fn clear_slow_drops_entries() {
        let drops = drops();
        {
            let cache: Cache<DropKey, DropValue> = new_cache(64);
            cache.insert(DropKey::new(1, &drops), DropValue::new(100, &drops));
            assert_eq!(drops.get(), 0);

            cache.clear_slow();
            assert_eq!(drops.get(), 2);

            cache.insert(DropKey::new(1, &drops), DropValue::new(200, &drops));
            assert_eq!(drops.get(), 2);
        }
        assert_eq!(drops.get(), 4);
    }

    #[test]
    fn clear_slow_panic_does_not_double_drop_entry() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        #[derive(Clone)]
        struct PanicOnFirstDrop(Drops);
        impl Drop for PanicOnFirstDrop {
            fn drop(&mut self) {
                let prev = self.0.get();
                self.0.set(prev + 1);
                if prev == 0 {
                    panic!("intentional panic from drop");
                }
            }
        }

        let drops = drops();
        {
            let cache: Cache<u64, PanicOnFirstDrop> = new_cache(64);
            cache.insert(1, PanicOnFirstDrop(drops.clone()));

            let result = catch_unwind(AssertUnwindSafe(|| cache.clear_slow()));
            assert!(result.is_err());
            assert_eq!(drops.get(), 1);
        }
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn epoch_remove() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());

        cache.insert(1, 100);
        assert_eq!(cache.remove(&1), Some(100));
        assert_eq!(cache.get(&1), None);

        cache.insert(1, 200);
        assert_eq!(cache.get(&1), Some(200));

        cache.clear();
        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.remove(&1), None);
    }

    #[test]
    fn no_stats_needs_drop() {
        let cache: NoStatsCache<String, String> = NoStatsCache::new(64, Default::default());

        cache.insert("a".to_string(), "b".to_string());
        assert_eq!(cache.get("a"), Some("b".to_string()));

        cache.insert("a".to_string(), "c".to_string());
        assert_eq!(cache.get("a"), Some("c".to_string()));

        cache.remove(&"a".to_string());
        assert_eq!(cache.get("a"), None);
    }

    #[test]
    fn no_stats_get_or_insert() {
        let cache: NoStatsCache<String, usize> = NoStatsCache::new(64, Default::default());

        let v = cache.get_or_insert_with_ref("hello", |s| s.len(), |s| s.to_string());
        assert_eq!(v, 5);

        let v2 = cache.get_or_insert_with_ref("hello", |_| 999, |s| s.to_string());
        assert_eq!(v2, 5);
    }

    #[test]
    fn epoch_concurrent() {
        let cache: EpochCache<u64, u64> = EpochCache::new(4096, Default::default());
        let n = iters(10_000);

        run_concurrent(4, |t| {
            for i in 0..n as u64 {
                match t {
                    0 => {
                        cache.insert(i % 50, i);
                    }
                    1 => {
                        let _ = cache.get(&(i % 50));
                    }
                    2 => {
                        if i % 100 == 0 {
                            cache.clear();
                        }
                    }
                    _ => {
                        let _ = cache.remove(&(i % 50));
                    }
                }
            }
        });
    }

    #[test]
    fn lock_free_basic() {
        let cache: LockFreeCache<u64, u64> = LockFreeCache::new(64, Default::default());

        assert_eq!(cache.get(&1), None);
        cache.insert(1, 100);
        assert_eq!(cache.get(&1), Some(100));
        cache.insert(1, 200);
        assert_eq!(cache.get(&1), Some(200));

        assert_eq!(cache.remove(&1), Some(200));
        assert_eq!(cache.get(&1), None);
        assert_eq!(cache.remove(&1), None);

        assert_eq!(cache.get_or_insert_with(1, |&k| k * 3), 3);
        assert_eq!(cache.get_or_insert_with(1, |_| unreachable!()), 3);
    }

    #[test]
    fn lock_free_concurrent_reads_are_consistent() {
        // A small cache so that writers constantly evict each other's entries.
        let cache: LockFreeCache<u64, [u64; 8]> = LockFreeCache::new(4, Default::default());
        let n = iters(10_000) as u64;

        run_concurrent(4, |t| {
            for i in 0..n {
                let k = i % 16;
                if t < 2 {
                    cache.insert(k, [k; 8]);
                } else if let Some(v) = cache.get(&k) {
                    assert_eq!(v, [k; 8]);
                }
            }
        });
    }

    #[test]
    fn lock_free_unaligned_tail_sizes() {
        macro_rules! check_size {
            ($k:ty, $v:ty, $make_k:expr, $make_v:expr) => {{
                let cache: LockFreeCache<$k, $v> = LockFreeCache::new(64, Default::default());
                for i in 0u8..32 {
                    let k = ($make_k)(i);
                    let v1 = ($make_v)(i);
                    let v2 = ($make_v)(i.wrapping_add(100));
                    cache.insert(k, v1);
                    assert_eq!(cache.get(&k), Some(v1));
                    cache.insert(k, v2);
                    assert_eq!(cache.get(&k), Some(v2));
                    assert_eq!(cache.remove(&k), Some(v2));
                    assert_eq!(cache.get(&k), None);
                }
            }};
        }

        // Exercise every size_of::<(K, V)>() % 8 remainder (1..=7) plus multi-word tails.
        check_size!(u8, u8, |i: u8| i, |i: u8| i.wrapping_mul(3)); // 2 bytes
        check_size!(u8, [u8; 2], |i: u8| i, |i: u8| [i, i ^ 0x55]); // 3 bytes
        check_size!(u16, u16, |i: u8| i as u16, |i: u8| (i as u16) * 257); // 4 bytes
        check_size!(u8, [u8; 4], |i: u8| i, |i: u8| [i, i + 1, i + 2, i + 3]); // 5 bytes
        check_size!(u16, [u8; 4], |i: u8| i as u16, |i: u8| [i, i + 1, i + 2, i + 3]); // 6 bytes
        check_size!(u8, [u8; 6], |i: u8| i, |i: u8| [i; 6]); // 7 bytes
        check_size!(u8, [u8; 8], |i: u8| i, |i: u8| [i; 8]); // 9 bytes
        check_size!(u16, [u8; 9], |i: u8| i as u16, |i: u8| [i; 9]); // 12 bytes
        check_size!([u8; 8], [u8; 7], |i: u8| [i; 8], |i: u8| [i.wrapping_mul(7); 7]); // 15 bytes
    }
}
