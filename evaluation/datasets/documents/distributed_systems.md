# Distributed Systems and Reliable Message Processing

## 1. Distributed Systems Overview

A distributed system consists of multiple independent processes
or services that communicate over a network to perform a shared task.

Each component may run on a different machine or process and may
fail independently.

Distributed systems introduce challenges such as:

- Network latency.
- Partial failures.
- Message duplication.
- Message loss.
- Concurrent execution.
- Data consistency.
- Service availability.

A reliable distributed system must handle these conditions
without assuming that every operation succeeds exactly once.

## 2. Synchronous and Asynchronous Communication

### Synchronous Communication

In synchronous communication, a caller sends a request and waits
for the receiving service to respond.

HTTP request-response APIs are a common example.

Synchronous communication is straightforward, but the caller
depends on the availability and response time of the receiving service.

If the downstream service becomes slow, the caller may also become
slow or exhaust its available resources.

### Asynchronous Communication

In asynchronous communication, a producer sends a message without
waiting for the consumer to complete the associated work.

A message broker or queue can temporarily store messages until
consumers process them.

This approach decouples producers from consumers and can absorb
temporary workload spikes.

However, asynchronous processing introduces challenges involving
message ordering, retries, duplicate delivery, and failure recovery.

## 3. Message Delivery Guarantees

Message delivery guarantees describe how a messaging system handles
messages when producers, brokers, or consumers fail.

### At-Most-Once Delivery

At-most-once delivery means a message is delivered zero or one times.

Messages are not redelivered after certain failures.

This approach avoids duplicate processing but may lose messages.

### At-Least-Once Delivery

At-least-once delivery ensures that a message is eventually delivered
one or more times, assuming the system recovers and retries continue.

A consumer may receive the same message multiple times.

Therefore, consumers should be designed to handle duplicate messages
safely.

### Exactly-Once Processing

Exactly-once processing means that the intended effect of an operation
is applied once, even when messages may be delivered more than once.

Achieving this guarantee across independent systems is difficult.

It generally requires cooperation between message processing,
transaction boundaries, deduplication, and external side effects.

A broker's exactly-once feature does not automatically guarantee
exactly-once effects in an external database or API.

## 4. Idempotency

An operation is idempotent when executing it multiple times has
the same intended effect as executing it once.

For example, setting a user's status to active is naturally
idempotent if repeated requests do not create additional changes.

Incrementing an account balance is not naturally idempotent because
repeating the operation changes the balance again.

An idempotency key allows a system to recognize repeated requests
as the same logical operation.

A common implementation stores:

- The idempotency key.
- The operation status.
- The original result.
- Relevant request metadata.

The system checks the key before executing a new operation.

A database UNIQUE constraint should enforce uniqueness of the key
within its defined scope.

The idempotency record and the business operation should be persisted
atomically whenever possible.

This prevents concurrent duplicate requests from both performing
the same business operation.

## 5. Retry Strategies

Retries allow a distributed system to recover from temporary failures.

Examples of potentially transient failures include:

- Network timeouts.
- Temporary service unavailability.
- Rate limiting.
- Database deadlocks.
- Serialization conflicts.

A retry strategy should distinguish transient errors from permanent
errors.

Retrying invalid requests or authorization failures usually does
not solve the underlying problem.

### Exponential Backoff

Exponential backoff increases the delay between consecutive attempts.

For example, a retry policy may use delays of approximately
1, 2, 4, and 8 seconds.

This reduces repeated requests during temporary service failures.

### Jitter

Jitter adds randomness to retry delays.

Without jitter, many clients may retry simultaneously after an outage,
creating another load spike.

### Retry Limits

Retries should have a maximum attempt count or deadline.

After exhausting the retry policy, the system may mark the operation
as failed or move the message to a dead-letter queue.

## 6. Dead-Letter Queues

A dead-letter queue stores messages that cannot be processed
successfully after the configured retry policy is exhausted.

It prevents permanently failing messages from blocking normal
message processing.

Dead-letter messages should preserve useful diagnostic information,
such as:

- Original message identifier.
- Failure reason.
- Number of attempts.
- Original creation time.
- Last processing time.

Operators should be able to inspect, replay, or discard these messages
according to an explicit recovery policy.

A dead-letter queue does not automatically fix failed messages.
It provides a controlled place for investigation and recovery.

## 7. Transactional Outbox Pattern

The transactional outbox pattern solves the dual-write problem
between a relational database and a message broker.

The dual-write problem occurs when an application must update
a database and publish a message as part of one logical operation.

For example:

1. An application updates an order in PostgreSQL.
2. It publishes an OrderCreated event to a message broker.

If the database commit succeeds but message publication fails,
other services may never learn about the order.

If the message is published before the database transaction commits,
consumers may observe an event for data that was never committed.

The transactional outbox pattern addresses this problem by storing
the business change and an outbox event in the same database
transaction.

A separate relay process reads unpublished outbox events and
publishes them to the message broker.

The relay marks events as published after successful delivery.

Because a relay may crash after publishing but before recording
the published state, the same event may be published more than once.

Consumers must therefore support idempotent processing.

## 8. Eventual Consistency

Eventual consistency means that replicas or services may temporarily
observe different versions of data, but they are expected to converge
if no new updates occur and communication continues successfully.

This model is common in distributed systems where immediate
synchronization across all components is too expensive or unavailable.

For example, an order service may update an order immediately,
while a reporting service receives the corresponding event later.

During this period, the reporting service may show outdated data.

Applications using eventual consistency should define:

- Acceptable propagation delays.
- How stale data is presented.
- How failed updates are retried.
- How missing events are detected.
- How inconsistent state is reconciled.

Eventual consistency does not mean that data will become consistent
without reliable delivery and recovery mechanisms.

## 9. Circuit Breaker Pattern

A circuit breaker prevents repeated calls to a downstream service
that is currently failing or responding too slowly.

It commonly has three states.

### Closed

Requests are allowed through.

The circuit breaker monitors failures and may open after
a configured failure threshold is reached.

### Open

Requests are rejected immediately without calling the downstream
service.

This prevents additional load on an unhealthy dependency.

### Half-Open

After a configured recovery interval, a limited number of test
requests are allowed.

If these requests succeed, the circuit returns to the closed state.

If they fail, it returns to the open state.

Circuit breakers help isolate failures and reduce cascading failures,
but they do not replace timeouts or retry policies.

## 10. Distributed Locks and Leases

A distributed lock coordinates access to a shared resource across
multiple processes or machines.

Unlike a local mutex, a distributed lock requires communication
through a shared coordination mechanism.

A lease is a lock granted for a limited period.

Leases help recover when a process crashes without releasing
its lock.

However, a process may continue running after its lease expires.

A second process may acquire the lease while the first process
is still performing work.

A fencing token helps protect the resource from stale lock holders.

Each new lease receives a monotonically increasing token.

The protected resource rejects operations carrying a token older
than the latest accepted token.

Fencing tokens are especially important when an expired lock holder
may continue executing after losing ownership.

## 11. Observability in Distributed Systems

Observability helps operators understand system behavior and diagnose
failures across multiple components.

Three common observability signals are:

### Logs

Logs record discrete events and contextual information.

Structured logs should include useful identifiers such as request IDs,
message IDs, and correlation IDs.

### Metrics

Metrics represent numerical measurements over time.

Examples include:

- Queue depth.
- Message processing rate.
- Retry count.
- Failure rate.
- Request latency.
- Consumer lag.

### Distributed Traces

Distributed traces show how a request or message flows through
multiple services.

Trace context can be propagated between services to connect related
operations.

Combining logs, metrics, and traces makes it easier to investigate
latency and failures in distributed workflows.

## 12. Graceful Failure and Recovery

Distributed components should assume that dependencies can become
unavailable.

Reliable recovery strategies include:

- Explicit connection and request timeouts.
- Bounded retries with backoff and jitter.
- Idempotent message processing.
- Durable message storage.
- Dead-letter handling.
- Health checks.
- Graceful shutdown.
- Recovery of abandoned work.

A system should also distinguish between a process being alive
and a process being ready to accept new work.

A liveness check indicates whether the process is running.

A readiness check indicates whether the process is prepared
to serve requests or process messages.
