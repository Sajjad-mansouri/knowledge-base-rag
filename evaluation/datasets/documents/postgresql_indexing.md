# PostgreSQL Indexing and Query Optimization

## 1. Database Index Fundamentals

A database index is a data structure that allows PostgreSQL to locate rows without scanning every row in a table. Without a suitable index, PostgreSQL may perform a sequential scan, reading table pages and checking rows against the query condition.

Indexes are separate database objects associated with tables. They improve the performance of certain read operations, including filtering, joining, sorting, and uniqueness checks. However, indexes require additional disk space and introduce maintenance overhead when rows are inserted, updated, or deleted.

An index is not automatically beneficial for every query. PostgreSQL's query planner estimates the cost of available execution strategies and chooses a plan based on table statistics, selectivity, estimated row counts, and other cost factors.

For example, an index on `users.email` can help a query that searches for a specific email address:

```sql
SELECT id, email
FROM users
WHERE email = 'user@example.com';
```

The usefulness of an index depends on the query pattern and data distribution. An index on a column that is rarely used in filtering or joining may provide little value while still increasing write costs.

## 2. B-Tree Indexes

B-Tree is PostgreSQL's default index access method. It is suitable for equality comparisons, range conditions, and ordered retrieval.

A B-Tree index maintains keys in a sorted structure, allowing PostgreSQL to navigate toward matching entries without scanning the entire index.

Typical operations supported by B-Tree indexes include:

- Equality comparisons using `=`.
- Range comparisons using `<`, `<=`, `>`, and `>=`.
- `BETWEEN` conditions.
- Ordered retrieval using `ORDER BY`.
- Prefix matching with `LIKE` when the pattern and collation allow index usage.

For example:

```sql
CREATE INDEX idx_orders_created_at
ON orders (created_at);
```

This index can help queries that retrieve orders within a time range:

```sql
SELECT id, created_at
FROM orders
WHERE created_at >= TIMESTAMP '2026-01-01'
  AND created_at < TIMESTAMP '2026-02-01';
```

B-Tree indexes are particularly effective when a query retrieves a relatively small portion of a table. If a query needs most rows, a sequential scan may be cheaper than repeatedly accessing table pages through an index.

## 3. Hash Indexes

Hash indexes are designed for equality comparisons. They use a hash function to map indexed values to hash entries.

For example:

```sql
CREATE INDEX idx_sessions_token_hash
ON sessions USING HASH (token);
```

A hash index can support a query such as:

```sql
SELECT id
FROM sessions
WHERE token = 'abc123';
```

Unlike B-Tree indexes, hash indexes do not support range comparisons or ordered retrieval. They cannot directly satisfy queries that require sorting by the indexed value.

Hash indexes are useful in specific equality-only access patterns, but B-Tree is generally the more flexible default choice. A hash index should be selected only after measuring the workload and confirming that its limitations are acceptable.

## 4. Composite Indexes

A composite index, also called a multicolumn index, contains more than one indexed column.

For example:

```sql
CREATE INDEX idx_orders_customer_status
ON orders (customer_id, status);
```

This index is particularly useful for queries that filter by the leading column, or by both columns:

```sql
SELECT id, status
FROM orders
WHERE customer_id = 42;

SELECT id, status
FROM orders
WHERE customer_id = 42
  AND status = 'pending';
```

Column order matters. A B-Tree composite index is most effective when query conditions constrain its leading columns.

An index on `(customer_id, status)` is not generally equivalent to an index on `(status, customer_id)`. A query filtering only by `status` may not benefit from the first index as effectively as a query filtering by `customer_id`.

When designing a composite index, developers should examine common query patterns rather than simply adding every filtered column to one index.

## 5. Covering Indexes and Index-Only Scans

A covering index contains all columns needed by a particular query. PostgreSQL may use an index-only scan when the index provides the requested values and the visibility map confirms that heap visibility checks can be avoided.

The `INCLUDE` clause allows developers to add non-key columns to a B-Tree index:

```sql
CREATE INDEX idx_orders_customer_covering
ON orders (customer_id)
INCLUDE (status, total_amount);
```

This index may support:

```sql
SELECT customer_id, status, total_amount
FROM orders
WHERE customer_id = 42;
```

Included columns are stored in index tuples but are not used as search keys or ordering keys.

An index-only scan is not guaranteed merely because all requested columns exist in the index. PostgreSQL may still need to visit the heap when visibility information is insufficient.

Covering indexes can reduce heap access for frequently executed queries, but adding too many included columns increases index size and write overhead.

## 6. Partial Indexes

A partial index contains entries only for rows that satisfy a specified predicate.

For example:

```sql
CREATE INDEX idx_orders_pending
ON orders (created_at)
WHERE status = 'pending';
```

This index stores entries only for pending orders. It can be useful when pending orders represent a small subset of a large table and queries frequently filter by that status.

A matching query might be:

```sql
SELECT id, created_at
FROM orders
WHERE status = 'pending'
ORDER BY created_at;
```

Partial indexes can reduce index size and maintenance costs compared with indexing every row.

However, PostgreSQL must be able to establish that the query condition implies the partial index predicate. If the query condition does not match or imply the predicate, the planner may not use the index.

Partial indexes are especially useful for queues, soft-deleted records, active subscriptions, and other workloads where queries repeatedly target a well-defined subset of rows.

## 7. GIN and GiST Indexes

PostgreSQL provides specialized index access methods for data types and operators that are not efficiently handled by ordinary B-Tree indexes.

### GIN Indexes

GIN stands for Generalized Inverted Index. It is designed for values that contain multiple searchable elements, such as arrays, JSONB documents, and full-text search vectors.

A GIN index on a JSONB column can support containment queries:

```sql
CREATE INDEX idx_products_attributes
ON products USING GIN (attributes);
```

Example query:

```sql
SELECT id
FROM products
WHERE attributes @> '{"color": "blue"}';
```

GIN indexes are useful when queries search for elements contained inside composite values. They can be relatively expensive to maintain during updates because one row may produce multiple index entries.

For PostgreSQL full-text search, a GIN index can be created on a `tsvector` expression:

```sql
CREATE INDEX idx_articles_search
ON articles USING GIN (
    to_tsvector('english', title || ' ' || body)
);
```

### GiST Indexes

GiST stands for Generalized Search Tree. It is a flexible index framework that supports specialized operators and data types.

GiST indexes are commonly used for geometric data, range types, and spatial operations through extensions such as PostGIS.

For example, a GiST index on a range column can support overlap queries:

```sql
CREATE INDEX idx_reservations_period
ON reservations USING GIST (reservation_period);
```

A query using the range-overlap operator can benefit from this index:

```sql
SELECT id
FROM reservations
WHERE reservation_period &&
      tstzrange(
          TIMESTAMPTZ '2026-01-01',
          TIMESTAMPTZ '2026-02-01'
      );
```

GIN and GiST solve different indexing problems. GIN is generally suited to inverted lookup over contained elements, while GiST provides a framework for searches based on relationships such as overlap, containment, and spatial proximity.

## 8. Index Selectivity and Cardinality

Selectivity describes how effectively a condition narrows the number of matching rows. A highly selective condition returns a small fraction of a table, while a low-selectivity condition matches a large fraction.

Cardinality describes the number of distinct values in a column or expression.

For example, an email column usually has high cardinality because most users have different email addresses. A boolean `is_active` column usually has low cardinality because it has only two possible values.

An index on a highly selective column is often useful for queries that retrieve a small number of rows. An index on a low-cardinality column may be less useful when each value matches a large portion of the table.

However, selectivity alone does not determine whether PostgreSQL uses an index. The planner also considers table size, correlation between physical row order and indexed values, cached pages, estimated I/O costs, and the number of rows that must be retrieved.

PostgreSQL uses statistics collected by `ANALYZE` to estimate data distribution and query cardinality. Stale statistics can lead to inaccurate row estimates and suboptimal execution plans.

## 9. Query Execution Plans

A query execution plan describes how PostgreSQL intends to execute a SQL statement.

The query planner evaluates possible strategies, including sequential scans, index scans, bitmap scans, joins, and sorting operations. It estimates their costs and selects a plan.

A plan is represented as a tree of plan nodes. Each node performs an operation and may consume rows produced by child nodes.

Common plan nodes include:

- `Seq Scan`: reads table rows sequentially.
- `Index Scan`: accesses an index and retrieves matching table rows.
- `Index Only Scan`: retrieves values from an index when heap visibility checks can be avoided.
- `Bitmap Index Scan`: identifies matching row locations through an index.
- `Bitmap Heap Scan`: retrieves table rows identified by a bitmap.
- `Nested Loop`: executes an inner operation for rows produced by an outer operation.
- `Hash Join`: joins relations using a hash table.
- `Sort`: orders rows according to specified expressions.

Understanding execution plans helps developers identify expensive operations, inaccurate estimates, unnecessary sorting, and missing or ineffective indexes.

## 10. EXPLAIN and EXPLAIN ANALYZE

`EXPLAIN` displays the execution plan PostgreSQL estimates for a query without executing the query.

Example:

```sql
EXPLAIN
SELECT id, email
FROM users
WHERE email = 'user@example.com';
```

`EXPLAIN ANALYZE` executes the query and reports actual execution information alongside planner estimates.

Example:

```sql
EXPLAIN ANALYZE
SELECT id, email
FROM users
WHERE email = 'user@example.com';
```

Important plan fields include:

- `cost`: estimated startup and total cost.
- `rows`: estimated number of output rows.
- `width`: estimated average row width.
- `actual time`: measured execution time.
- `actual rows`: actual number of rows produced.
- `loops`: number of times a plan node executed.

Large differences between estimated and actual row counts may indicate stale statistics or inaccurate selectivity estimates.

`EXPLAIN ANALYZE` executes the statement. For data-modifying statements, it performs the modification unless the statement is safely wrapped in a transaction that is rolled back.

Developers should compare estimated and actual plans when diagnosing performance problems rather than assuming that the presence of an index guarantees efficient execution.

## 11. Sequential Scan vs. Index Scan

A sequential scan reads table pages in physical order and evaluates rows against the query condition. It is often efficient when a query needs a large portion of a table or when the table is small.

An index scan traverses an index to locate matching row references and then retrieves the corresponding table rows. It is often efficient when a query needs a small subset of a large table.

A bitmap scan is an alternative strategy that collects matching row locations before visiting table pages. It can reduce random heap access when many rows match an index condition.

PostgreSQL may choose a sequential scan even when a suitable index exists. This does not necessarily indicate a missing index or planner defect. A sequential scan can be cheaper when many rows match or table pages are already cached.

Forcing index usage is generally not a substitute for understanding query plans, statistics, and data distribution.

## 12. Common Indexing Anti-Patterns

Poor indexing decisions can increase storage usage and reduce write performance without improving important queries.

### Creating Indexes Without Query Evidence

Adding indexes to every column is wasteful. Each index requires storage and must be maintained during data modifications.

Indexes should be based on actual filtering, joining, sorting, and uniqueness requirements.

### Duplicating Equivalent Indexes

Creating multiple indexes with identical or overlapping definitions may increase write costs without providing meaningful additional query benefits.

Before adding an index, developers should inspect existing indexes and determine whether an existing composite index already supports the query.

### Ignoring Composite Index Column Order

A composite index should reflect common query patterns. An index with the wrong leading column may not efficiently support the intended queries.

### Applying Functions to Indexed Columns

A query that applies a function to an indexed column may not use an ordinary index on that column.

For example:

```sql
SELECT id
FROM users
WHERE LOWER(email) = 'user@example.com';
```

A matching expression index may help:

```sql
CREATE INDEX idx_users_lower_email
ON users (LOWER(email));
```

### Ignoring Write Amplification

Every additional index increases the work required for inserts, updates, and deletes. Tables with frequent writes should avoid unnecessary indexes.

### Trusting Index Presence Instead of Measuring Performance

An index existing on a table does not prove that PostgreSQL uses it or that using it is faster.

Developers should inspect execution plans, compare actual row counts and execution times, and evaluate representative workloads before changing index definitions.

## 13. Index Maintenance and Monitoring

Index maintenance helps PostgreSQL preserve useful statistics and healthy database performance.

`ANALYZE` collects statistics used by the query planner:

```sql
ANALYZE orders;
```

`VACUUM` helps reclaim reusable space and maintain visibility information. Routine vacuuming is important for controlling table and index bloat and supporting efficient index-only scans.

`REINDEX` rebuilds an index. It may be useful when an index is corrupted or when rebuilding is necessary to address certain forms of index bloat.

PostgreSQL's `pg_stat_user_indexes` view provides usage statistics for indexes:

```sql
SELECT
    relname,
    indexrelname,
    idx_scan,
    idx_tup_read,
    idx_tup_fetch
FROM pg_stat_user_indexes
ORDER BY idx_scan DESC;
```

Index monitoring should consider workload patterns and observation periods. An index with a low scan count may still be important for infrequent but critical queries, uniqueness enforcement, or foreign-key-related operations.

Effective index management combines query-plan analysis, workload observation, appropriate statistics, and careful measurement of read and write performance.