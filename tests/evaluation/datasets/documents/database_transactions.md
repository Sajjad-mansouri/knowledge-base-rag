# Database Transactions and Concurrency

## 1. Database Transactions

A database transaction is a sequence of database operations treated as
a single logical unit of work.

A transaction must either complete successfully or be rolled back.
This prevents partially completed operations from leaving the database
in an inconsistent state.

For example, transferring money between two bank accounts requires
decreasing the balance of one account and increasing the balance of
another account. Both operations must succeed together.

## 2. ACID Properties

ACID describes four fundamental properties of reliable database
transactions.

### Atomicity

Atomicity guarantees that all operations within a transaction succeed
or none of them are applied.

If one operation fails, the transaction is rolled back.

### Consistency

Consistency ensures that a transaction moves the database from one
valid state to another valid state.

Database constraints, foreign keys, and application-level validation
help maintain consistency.

### Isolation

Isolation controls how concurrent transactions interact with each
other.

A transaction should not observe intermediate changes made by another
transaction unless the selected isolation level explicitly permits it.

### Durability

Durability guarantees that committed changes survive system failures,
such as a database process restart.

Database write-ahead logging is one mechanism used to support durability.

## 3. Transaction Isolation Levels

SQL databases commonly provide several transaction isolation levels.

### Read Uncommitted

Read Uncommitted is the weakest isolation level.

A transaction may read changes made by another transaction before
those changes are committed. This behavior is known as a dirty read.

### Read Committed

Read Committed prevents dirty reads.

A transaction can only read data committed before each individual
query begins.

However, repeated queries within the same transaction may return
different results if another transaction commits changes between them.
This is known as a non-repeatable read.

### Repeatable Read

Repeatable Read guarantees that rows read by a transaction remain
consistent when read again within that transaction.

The exact behavior regarding phantom reads depends on the database
implementation.

PostgreSQL implements Repeatable Read using snapshot isolation and
prevents phantom reads in this isolation level.

### Serializable

Serializable provides the strongest standard isolation guarantee.

Concurrent transactions behave as if they had executed sequentially.

The database may abort transactions when it detects serialization
conflicts. Applications must be prepared to retry those transactions.

## 4. Common Concurrency Problems

### Dirty Read

A dirty read occurs when a transaction reads data written by another
transaction that has not yet committed.

If the other transaction rolls back, the first transaction has read
data that was never permanently stored.

### Non-Repeatable Read

A non-repeatable read occurs when a transaction reads the same row
twice and gets different values because another transaction committed
an update between the two reads.

### Phantom Read

A phantom read occurs when a transaction repeats a query and finds
additional or missing rows because another transaction committed
changes that affect the query's result set.

### Lost Update

A lost update occurs when two transactions read the same value,
calculate new values independently, and overwrite each other's
changes.

The update from one transaction is effectively lost.

## 5. Pessimistic and Optimistic Locking

### Pessimistic Locking

Pessimistic locking prevents conflicting transactions from modifying
the same data simultaneously.

In PostgreSQL, SELECT ... FOR UPDATE locks selected rows until the
transaction completes.

Other transactions attempting conflicting updates or locks must wait
until the lock is released.

Pessimistic locking is useful when conflicts are expected and
preventing concurrent modifications is important.

### Optimistic Locking

Optimistic locking allows transactions to proceed without acquiring
exclusive locks in advance.

A version column can be used to detect whether a record has changed
since it was read.

An update succeeds only if the stored version still matches the
version originally observed by the transaction.

If another transaction has already modified the record, the update
affects no rows or raises a concurrency conflict, depending on the
implementation.

The application must detect the conflict and decide whether to retry
or reject the operation.

## 6. Database Deadlocks

A deadlock occurs when two or more transactions wait indefinitely for
resources held by each other.

For example:

- Transaction A locks row 1 and waits for row 2.
- Transaction B locks row 2 and waits for row 1.

Neither transaction can continue.

PostgreSQL detects deadlocks and aborts one of the involved
transactions to break the cycle.

Applications should handle deadlock errors and may retry the aborted
transaction when the operation is safe to repeat.

A common prevention strategy is to acquire locks in a consistent
order across transactions.

## 7. Transaction Retry Strategies

Some database errors are temporary and can be resolved by retrying
the transaction.

Examples include serialization failures and deadlock detection.

A reliable retry strategy should:

- Retry only errors known to be transient.
- Limit the maximum number of attempts.
- Use exponential backoff between attempts.
- Avoid retrying non-idempotent external side effects.
- Ensure each retry starts with a fresh transaction.

Retries should not be unlimited because repeated failures can increase
database load and latency.

## 8. Database Constraints and Integrity

Database constraints enforce data integrity independently of
application code.

Common constraints include:

- PRIMARY KEY: uniquely identifies each row.
- FOREIGN KEY: enforces relationships between tables.
- UNIQUE: prevents duplicate values.
- NOT NULL: prevents missing values.
- CHECK: enforces a Boolean condition on stored values.

Constraints are particularly important in concurrent systems because
application-level checks alone cannot reliably prevent all race
conditions.

For example, checking whether an email address exists before inserting
a new user is not sufficient to guarantee uniqueness under concurrent
requests. A UNIQUE constraint provides the final guarantee.
