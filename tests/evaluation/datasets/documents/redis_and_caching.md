# Redis and Caching

## 1. What Is Caching?

Caching stores frequently accessed data in a faster storage layer
to reduce response time and the load on slower systems.

Instead of repeatedly querying a primary database, an application
can retrieve previously computed or fetched data from a cache.

Caching is commonly used for:

- Frequently accessed database records.
- API responses.
- User sessions.
- Computed results.
- Temporary application data.

A cache improves performance, but introduces additional complexity
because cached data can become stale.

## 2. Redis Overview

Redis is an in-memory data store commonly used as a cache,
message broker, and data structure server.

Redis supports several data structures, including:

- Strings.
- Hashes.
- Lists.
- Sets.
- Sorted sets.
- Streams.

Redis operations are generally fast because data is primarily
served from memory.

Redis can also persist data using snapshots or append-only files,
but persistence configuration and guarantees depend on the selected
strategy.

When Redis is used only as a cache, the application should be able
to recover if cached data disappears.

## 3. Cache-Aside Pattern

Cache-aside is a common caching strategy in backend applications.

The application manages both the cache and the primary data store.

The typical read flow is:

1. Check whether the requested value exists in the cache.
2. If it exists, return the cached value.
3. If it does not exist, query the primary database.
4. Store the retrieved value in the cache.
5. Return the value to the caller.

Cache-aside is useful when an application wants control over
which data is cached and when cache entries are populated.

However, cache misses require a database query, and concurrent
requests for the same missing key may produce duplicate database
queries.

## 4. Write-Through Caching

In write-through caching, data is written to the cache and the
primary data store as part of the same application-level write flow.

The application updates the cache whenever it updates the database.

This approach helps keep cached values fresh, but increases write
latency because each write must also update the cache.

The application must define how to handle failures when one storage
system succeeds and the other fails.

## 5. Write-Behind Caching

Write-behind caching updates the cache first and delays writing
changes to the primary database.

The database update happens asynchronously or in batches.

This strategy can improve write performance, but introduces a risk
of data loss if cached changes are lost before they reach the
primary database.

Write-behind is appropriate only when the system can tolerate
delayed persistence and has a reliable mechanism for processing
pending writes.

## 6. Time To Live (TTL)

Time To Live defines how long a cache entry remains valid.

After its TTL expires, Redis automatically makes the key eligible
for expiration.

For example, an application may cache a product catalog entry
for five minutes.

TTL helps prevent cache entries from remaining stale indefinitely.

However, expiration does not guarantee that the next request will
immediately receive fresh data if the cache is repopulated from
an outdated source.

TTL should be selected based on data update frequency and the
application's consistency requirements.

## 7. Cache Invalidation

Cache invalidation removes or updates cached data when the
underlying source data changes.

It is one of the most difficult aspects of caching because the
application must prevent outdated values from being served.

Common invalidation strategies include:

- Time-based expiration using TTL.
- Explicit deletion after a successful database update.
- Updating the cached value after a database write.
- Event-driven invalidation when data changes.

Explicit invalidation can still fail if the database update succeeds
but the cache deletion fails.

A reliable design should consider how to recover from such failures.

## 8. Cache Stampede

A cache stampede occurs when a popular cache entry expires or becomes
unavailable and many requests simultaneously attempt to regenerate it.

These requests may all query the database or call an expensive
external service, creating a sudden load spike.

Common mitigation techniques include:

- Request coalescing: allow one request to regenerate the value
  while other requests wait for its result.
- Distributed locking: coordinate cache regeneration across
  application instances.
- TTL jitter: add random variation to expiration times.
- Background refresh: refresh frequently accessed values before
  they expire.

## 9. Cache Penetration and Cache Avalanche

### Cache Penetration

Cache penetration happens when requests repeatedly query data that
does not exist in the database.

Because missing results are not cached, every request reaches
the primary database.

Negative caching can reduce this problem by temporarily caching
that a requested record does not exist.

### Cache Avalanche

A cache avalanche occurs when many cache entries expire at nearly
the same time or when the cache becomes unavailable.

A large number of requests may then reach the database
simultaneously.

TTL jitter, fallback strategies, and gradual cache recovery can
help reduce the impact.

## 10. Cache Consistency

Cache consistency describes how closely cached data reflects
the current state of the primary data store.

Strong consistency is difficult to guarantee when the database
and cache are separate systems.

For example:

1. An application updates a database record.
2. The database transaction commits successfully.
3. The application attempts to delete the corresponding cache key.
4. Redis is temporarily unavailable.
5. The old cached value remains accessible.

The application needs an explicit strategy for handling this failure.

Possible approaches include short TTLs, retry mechanisms,
event-driven invalidation, and the transactional outbox pattern.

## 11. Redis as a Distributed Lock Manager

Redis can be used to coordinate access to shared resources across
multiple application instances.

A basic distributed lock can be acquired using SET with NX
and an expiration time.

The NX option ensures that the key is created only if it does
not already exist.

A unique ownership token should be stored with the lock.

When releasing the lock, the application must verify that the
stored token matches its own token.

This prevents one client from accidentally releasing a lock
acquired by another client.

Lock expiration is important because a client may crash while
holding a lock.

However, distributed locks require careful handling of expiration,
network delays, and ownership guarantees.

## 12. Redis Persistence and Cache Reliability

Redis supports two major persistence mechanisms.

### RDB Snapshots

RDB creates point-in-time snapshots of the dataset.

Snapshots can be useful for backups and faster recovery, but
changes made after the latest snapshot may be lost.

### Append-Only File (AOF)

AOF records write operations so Redis can reconstruct its dataset
by replaying those operations.

AOF can provide better durability depending on its fsync policy,
but may require more storage and recovery time.

When Redis is used as a disposable cache, the application should
not depend on Redis persistence as the only source of truth.

The primary database should remain authoritative.
