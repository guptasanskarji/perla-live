"""Curated 8-pillar Senior SWE (5 YoE) starter skill DAG and active-recall cards.

Every concept and starter card follows the locked teaching contract:
- 5 YoE Calibration (Basics first + Senior SWE production trade-offs & failure modes)
- Intern-Simple Roman Hinglish (Latin script, NEVER Devanagari) + authentic English tech terms
- Sticky 'Yaad Rakhne Ka Trick' (memory_trick) on every card
- 3-Level Hint Ladder support (hint_1 Nudge, hint_2 Mechanism)
"""

from __future__ import annotations

from dataclasses import dataclass

PILLARS: tuple[str, ...] = (
    "Concurrency & Async",
    "Distributed Systems",
    "Database Internals",
    "System Design & Scale",
    "Clean Architecture & APIs",
    "Testing & Verification",
    "Debugging & Reliability",
    "DSA & Security",
)


@dataclass(frozen=True)
class ConceptSeed:
    id: str
    pillar: str
    title: str
    summary: str


@dataclass(frozen=True)
class CardSeed:
    concept_id: str
    card_type: str
    bloom_level: int
    prompt: str
    hint_1: str
    hint_2: str
    expected_points: tuple[str, ...]
    memory_trick: str
    mental_model: str


# 44 high-signal Senior SWE concepts across all 8 pillars
CONCEPT_SEEDS: tuple[ConceptSeed, ...] = (
    # 1. Concurrency & Async (6)
    ConceptSeed(
        id="async.event_loop",
        pillar="Concurrency & Async",
        title="Event Loop & Cooperative Scheduling",
        summary="Single-threaded event loop switches tasks only at await points; blocking CPU/sync I/O stalls all coroutines.",
    ),
    ConceptSeed(
        id="async.cancellation",
        pillar="Concurrency & Async",
        title="Async Task Cancellation & Cleanup",
        summary="CancelledError inherits from BaseException (Python 3.8+); swallowing it breaks graceful shutdown and leaks locks.",
    ),
    ConceptSeed(
        id="conc.thread_vs_async",
        pillar="Concurrency & Async",
        title="Threads vs Asyncio vs Multiprocessing",
        summary="Asyncio excels at high-concurrency I/O, threads suit blocking C/I/O libs, and processes bypass GIL for CPU-bound work.",
    ),
    ConceptSeed(
        id="conc.locks_deadlocks",
        pillar="Concurrency & Async",
        title="Locks, Mutexes & Deadlock Prevention",
        summary="Deadlocks need 4 Coffman conditions; prevent them via lock ordering, bounded timeouts, and minimal critical sections.",
    ),
    ConceptSeed(
        id="conc.memory_model",
        pillar="Concurrency & Async",
        title="Memory Visibility, Atomics & Race Conditions",
        summary="Shared mutable state without synchronization causes torn reads/lost updates due to CPU caches and compiler reordering.",
    ),
    ConceptSeed(
        id="conc.backpressure",
        pillar="Concurrency & Async",
        title="Backpressure & Bounded Queues",
        summary="Unbounded queues hide slow consumers until OOM; bounded queues + load shedding keep latency and memory predictable.",
    ),
    # 2. Distributed Systems (6)
    ConceptSeed(
        id="dist.idempotency",
        pillar="Distributed Systems",
        title="Idempotency Keys & Exactly-Once Effects",
        summary="Networks deliver at-least-once; pair client idempotency keys with DB unique constraints in the same transaction.",
    ),
    ConceptSeed(
        id="dist.retries_jitter",
        pillar="Distributed Systems",
        title="Retries, Exponential Backoff & Jitter",
        summary="Naive retries create thundering-herd retry storms; use bounded exponential backoff with full jitter and retry budgets.",
    ),
    ConceptSeed(
        id="dist.cap_pacelc",
        pillar="Distributed Systems",
        title="CAP & PACELC Trade-offs",
        summary="During partitions choose Consistency vs Availability; even without partitions (PACELC), trade Latency vs Consistency.",
    ),
    ConceptSeed(
        id="dist.consensus_raft",
        pillar="Distributed Systems",
        title="Quorum, Leader Election & Raft Basics",
        summary="Majority quorum (N/2 + 1) prevents split-brain writes; Raft ties leader authority to monotonically increasing terms.",
    ),
    ConceptSeed(
        id="dist.outbox_saga",
        pillar="Distributed Systems",
        title="Transactional Outbox & Saga Pattern",
        summary="Dual-writing DB + Kafka loses events on crash; write state + outbox row in one DB transaction and relay asynchronously.",
    ),
    ConceptSeed(
        id="dist.distributed_locks",
        pillar="Distributed Systems",
        title="Distributed Locks & Fencing Tokens",
        summary="TTL-based Redis locks break on GC pauses; storage layers need monotonically increasing fencing tokens to reject stale holders.",
    ),
    # 3. Database Internals (6)
    ConceptSeed(
        id="db.btree_indexes",
        pillar="Database Internals",
        title="B-Tree Composite Indexes & Leftmost Prefix",
        summary="Composite index (a, b) speeds equality on a + range on b; leading range or low-selectivity columns break index pruning.",
    ),
    ConceptSeed(
        id="db.wal_durability",
        pillar="Database Internals",
        title="Write-Ahead Log (WAL) & Crash Recovery",
        summary="Append-only sequential WAL writes with fsync guarantee Durability before dirty data pages flush to disk.",
    ),
    ConceptSeed(
        id="db.mvcc_isolation",
        pillar="Database Internals",
        title="MVCC, Isolation Levels & Write Skew",
        summary="Snapshot Isolation (Postgres Repeatable Read) prevents dirty/non-repeatable reads but still allows write skew without locks/SSI.",
    ),
    ConceptSeed(
        id="db.query_plans",
        pillar="Database Internals",
        title="EXPLAIN ANALYZE & Query Plan Tuning",
        summary="Spot seq scans, high buffer reads, stale row-count estimates, and N+1 loops before throwing bigger hardware at DBs.",
    ),
    ConceptSeed(
        id="db.connection_pooling",
        pillar="Database Internals",
        title="DB Connection Pooling & Pool Exhaustion",
        summary="Every DB connection eats RAM and context switches; bound pool size, set acquire timeouts, and avoid holding conns across HTTP calls.",
    ),
    ConceptSeed(
        id="db.sharding_replication",
        pillar="Database Internals",
        title="Read Replicas, Replication Lag & Sharding",
        summary="Async replicas serve stale reads (read-your-own-writes bug); shard keys must avoid hot partitions and cross-shard joins.",
    ),
    # 4. System Design & Scale (6)
    ConceptSeed(
        id="sys.caching_stampede",
        pillar="System Design & Scale",
        title="Cache Invalidation & Thundering Herd / Stampede",
        summary="Hot-key expiry triggers simultaneous DB hits; mitigate with singleflight/request coalescing, TTL jitter, and stale-while-revalidate.",
    ),
    ConceptSeed(
        id="sys.rate_limiting",
        pillar="System Design & Scale",
        title="Rate Limiting (Token Bucket vs Sliding Window)",
        summary="Token bucket allows controlled bursts with smooth refill; distributed limiters need atomic Redis Lua scripts and fail-open/closed policy.",
    ),
    ConceptSeed(
        id="sys.queues_streams",
        pillar="System Design & Scale",
        title="Message Queues vs Event Logs (Kafka)",
        summary="Queues delete on ack for task workers; partitioned logs retain ordered history for replay and multiple independent consumer groups.",
    ),
    ConceptSeed(
        id="sys.load_balancing",
        pillar="System Design & Scale",
        title="L4 vs L7 Load Balancing & Health Checks",
        summary="L7 routes by HTTP path/headers; active health checks must avoid cascading restarts when a downstream dependency blips.",
    ),
    ConceptSeed(
        id="sys.consistent_hashing",
        pillar="System Design & Scale",
        title="Consistent Hashing & Virtual Nodes",
        summary="Hash rings remap only K/N keys when nodes join/leave; virtual nodes smooth key distribution and prevent uneven hot shards.",
    ),
    ConceptSeed(
        id="sys.observability",
        pillar="System Design & Scale",
        title="Observability: Logs, Metrics, Traces & p99",
        summary="Averages hide pain; track RED/USE metrics, p95/p99 tail latency, structured logs with correlation IDs, and bounded metric cardinality.",
    ),
    # 5. Clean Architecture & APIs (5)
    ConceptSeed(
        id="arch.boundaries_di",
        pillar="Clean Architecture & APIs",
        title="Module Boundaries & Dependency Inversion",
        summary="Core business logic should depend on narrow interfaces/protocols, not concrete DB/HTTP SDKs, keeping tests fast and refactors safe.",
    ),
    ConceptSeed(
        id="arch.api_contracts",
        pillar="Clean Architecture & APIs",
        title="Backward-Compatible APIs & Cursor Pagination",
        summary="Offset pagination drifts and slows at deep pages; use stable keyset/cursor pagination and additive backward-compatible schemas.",
    ),
    ConceptSeed(
        id="arch.error_taxonomy",
        pillar="Clean Architecture & APIs",
        title="Error Taxonomy: Retryable vs Terminal",
        summary="Distinguish 4xx client/validation faults from 5xx transient failures; never swallow exceptions or leak raw stack traces to clients.",
    ),
    ConceptSeed(
        id="arch.state_machines",
        pillar="Clean Architecture & APIs",
        title="Explicit State Machines vs Boolean Flags",
        summary="Multiple booleans allow illegal states (paid + cancelled); explicit state enums + guarded transitions enforce invariants.",
    ),
    ConceptSeed(
        id="arch.migrations",
        pillar="Clean Architecture & APIs",
        title="Zero-Downtime Expand-and-Contract Migrations",
        summary="Never drop/rename live columns in one deploy; Expand (add new) -> Dual-write/Backfill -> Switch reads -> Contract (drop old).",
    ),
    # 6. Testing & Verification (5)
    ConceptSeed(
        id="test.mock_boundaries",
        pillar="Testing & Verification",
        title="Test Boundaries: Fakes vs Over-Mocking",
        summary="Over-mocking internals couples tests to implementation details; mock only external I/O boundaries and prefer in-memory fakes.",
    ),
    ConceptSeed(
        id="test.contract_tests",
        pillar="Testing & Verification",
        title="API & Event Contract Testing",
        summary="Schema/contract tests catch breaking producer-consumer payload drift in CI before integration or production deploys fail.",
    ),
    ConceptSeed(
        id="test.property_hypothesis",
        pillar="Testing & Verification",
        title="Property-Based Testing & Invariants",
        summary="Instead of 3 handpicked examples, test universal invariants (round-trip, idempotency, monotonicity) across generated edge cases.",
    ),
    ConceptSeed(
        id="test.flaky_async",
        pillar="Testing & Verification",
        title="Eliminating Flaky Async & Time-Dependent Tests",
        summary="Replace arbitrary sleep(0.5) with explicit Event/Condition waits, injected clocks, and deterministic task cleanup.",
    ),
    ConceptSeed(
        id="test.load_chaos",
        pillar="Testing & Verification",
        title="Load Testing, Latency Budgets & Fault Injection",
        summary="Test steady-state + spike load + dependency timeouts/500s to verify circuit breakers, pools, and p99 budgets before launch.",
    ),
    # 7. Debugging & Reliability (5)
    ConceptSeed(
        id="ops.root_cause_5whys",
        pillar="Debugging & Reliability",
        title="Structured Incident Triage & 5-Whys RCA",
        summary="Mitigate blast radius first (rollback/feature flag), then bisect symptoms using evidence; blameless RCAs fix systemic gaps.",
    ),
    ConceptSeed(
        id="ops.profiling_memory",
        pillar="Debugging & Reliability",
        title="CPU/Memory Profiling & Leak Detection",
        summary="Measure before optimizing; catch unbounded caches, lingering references, and FD leaks using flamegraphs and heap diffs.",
    ),
    ConceptSeed(
        id="ops.circuit_breakers",
        pillar="Debugging & Reliability",
        title="Timeouts, Bulkheads & Circuit Breakers",
        summary="Missing timeouts hang worker pools; pair per-call timeouts with bulkheads and circuit breakers to fail fast during outages.",
    ),
    ConceptSeed(
        id="ops.graceful_shutdown",
        pillar="Debugging & Reliability",
        title="Graceful Shutdown & SIGTERM Drain",
        summary="On SIGTERM, fail readiness probe, stop new traffic, finish in-flight requests within deadline, and flush buffers/DB pools.",
    ),
    ConceptSeed(
        id="ops.slis_slos",
        pillar="Debugging & Reliability",
        title="SLIs, SLOs & Error Budgets",
        summary="SLI measures user-facing health, SLO sets the target (e.g. 99.9%), and error budget balances feature velocity vs reliability work.",
    ),
    # 8. DSA & Security (5)
    ConceptSeed(
        id="dsa.sliding_window",
        pillar="DSA & Security",
        title="Sliding Window & Two-Pointer Patterns",
        summary="Maintain monotonic window invariants to drop O(N^2) subarray/substring scans to O(N) time and O(K) space.",
    ),
    ConceptSeed(
        id="dsa.graphs_shortest_path",
        pillar="DSA & Security",
        title="BFS, Topological Sort & Dijkstra Shortest Path",
        summary="BFS finds unweighted shortest paths, Kahn/DFS topo-sort resolves DAG dependencies, and Dijkstra handles non-negative weights.",
    ),
    ConceptSeed(
        id="dsa.dp_state",
        pillar="DSA & Security",
        title="Dynamic Programming: State & Transition Design",
        summary="Define minimal state, recurrence transition, and base cases first; memoize top-down then optimize space bottom-up if needed.",
    ),
    ConceptSeed(
        id="sec.authn_oauth_pkce",
        pillar="DSA & Security",
        title="AuthN vs AuthZ, JWT Pitfalls & OAuth PKCE",
        summary="AuthN proves identity, AuthZ checks permissions; keep JWTs short-lived, verify alg/iss/aud, and use PKCE for public OAuth clients.",
    ),
    ConceptSeed(
        id="sec.ssrf_injection",
        pillar="DSA & Security",
        title="SQL Injection, SSRF & Least-Privilege Defense",
        summary="Use parameterized queries for SQLi; block private/link-local IPs after DNS resolution (including redirects) to prevent SSRF.",
    ),
)

# Prerequisite DAG edges: (prereq_id, child_id, weight) — strictly acyclic!
CONCEPT_EDGES: tuple[tuple[str, str, float], ...] = (
    # Concurrency & Async
    ("async.event_loop", "async.cancellation", 0.8),
    ("async.event_loop", "conc.thread_vs_async", 0.6),
    ("async.cancellation", "conc.backpressure", 0.7),
    ("conc.locks_deadlocks", "conc.memory_model", 0.6),
    ("conc.thread_vs_async", "conc.backpressure", 0.5),
    # Distributed Systems
    ("dist.idempotency", "dist.retries_jitter", 0.8),
    ("dist.retries_jitter", "dist.outbox_saga", 0.7),
    ("dist.idempotency", "dist.outbox_saga", 0.8),
    ("dist.cap_pacelc", "dist.consensus_raft", 0.8),
    ("dist.consensus_raft", "dist.distributed_locks", 0.7),
    # Database Internals
    ("db.btree_indexes", "db.query_plans", 0.8),
    ("db.wal_durability", "db.mvcc_isolation", 0.6),
    ("db.mvcc_isolation", "db.sharding_replication", 0.7),
    ("db.mvcc_isolation", "dist.outbox_saga", 0.7),
    ("db.connection_pooling", "ops.graceful_shutdown", 0.5),
    # System Design & Scale
    ("sys.caching_stampede", "sys.rate_limiting", 0.5),
    ("sys.consistent_hashing", "db.sharding_replication", 0.7),
    ("sys.queues_streams", "dist.outbox_saga", 0.6),
    ("sys.load_balancing", "ops.graceful_shutdown", 0.6),
    ("sys.observability", "ops.slis_slos", 0.8),
    # Clean Architecture & APIs
    ("arch.boundaries_di", "test.mock_boundaries", 0.7),
    ("arch.api_contracts", "arch.migrations", 0.7),
    ("arch.api_contracts", "test.contract_tests", 0.7),
    ("arch.error_taxonomy", "dist.retries_jitter", 0.7),
    ("arch.state_machines", "dist.outbox_saga", 0.5),
    # Testing & Verification
    ("test.mock_boundaries", "test.contract_tests", 0.6),
    ("async.event_loop", "test.flaky_async", 0.7),
    ("sys.observability", "test.load_chaos", 0.6),
    # Debugging & Reliability
    ("ops.root_cause_5whys", "ops.profiling_memory", 0.5),
    ("ops.profiling_memory", "ops.graceful_shutdown", 0.5),
    ("dist.retries_jitter", "ops.circuit_breakers", 0.8),
    ("conc.backpressure", "ops.circuit_breakers", 0.6),
    # DSA & Security
    ("dsa.graphs_shortest_path", "dsa.dp_state", 0.6),
    ("arch.api_contracts", "sec.authn_oauth_pkce", 0.5),
    ("sec.authn_oauth_pkce", "sec.ssrf_injection", 0.5),
)

# 44 curated starter active-recall cards (1 per concept), each with sticky Yaad Rakhne Ka Trick
STARTER_CARDS: tuple[CardSeed, ...] = (
    # 1. Concurrency & Async
    CardSeed(
        concept_id="async.event_loop",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Basics + 5 YoE Prod: FastAPI async endpoint ke andar kisi ne `requests.get()` ya "
            "`time.sleep(2)` call kar diya. Event loop level pe kya hota hai aur 500 concurrent "
            "requests pe p99 latency kyun explode karti hai? Fix kya hoga?"
        ),
        hint_1="Event loop kitne OS threads pe chalta hai, aur coroutine control kab yield karti hai?",
        hint_2="Sync blocking calls `await` nahi karte, toh pura single-threaded event loop freeze ho jaata hai jab tak call return na ho.",
        expected_points=(
            "Single-threaded cooperative scheduling yields only at await",
            "Sync I/O blocks entire event loop stalling all other coroutines",
            "Use async client (httpx/aiohttp) or offload blocking work via asyncio.to_thread / executor",
            "Monitor event loop lag metric in prod",
        ),
        memory_trick="Event Loop = Ek akela barista — agar woh khud coffee beans peesne baith gaya (blocking call), toh poori line ruk jaayegi!",
        mental_model="Asyncio is cooperative, not preemptive: never block the event loop thread with sync I/O or heavy CPU.",
    ),
    CardSeed(
        concept_id="async.cancellation",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "FastAPI background task ek lock hold kar raha hai aur shutdown pe `CancelledError` aata hai. "
            "Agar code mein `except BaseException:` laga ke error swallow kar liya, ya `finally:` ke "
            "cleanup mein `await` ke time dobara cancel aa gaya — kya tootega?"
        ),
        hint_1="Python 3.8+ mein `asyncio.CancelledError` kis base class se inherit karta hai?",
        hint_2="Swallowing CancelledError task ko zombie bana deta hai; cleanup ko `finally` + re-raise (aur critical cleanup pe `asyncio.shield` / timeout) chahiye.",
        expected_points=(
            "CancelledError inherits from BaseException since Python 3.8 (not Exception)",
            "Swallowing CancelledError breaks task cancellation and graceful shutdown",
            "Release locks/resources in finally and always re-raise CancelledError",
            "Guard critical async cleanup with bounded timeout or asyncio.shield",
        ),
        memory_trick="Cancel = Fire Alarm — alarm sun ke lock chhodo aur bahar niklo (re-raise), alarm mute mat karo!",
        mental_model="Always clean up in finally and re-raise CancelledError so parent task groups and shutdown deadlines stay deterministic.",
    ),
    CardSeed(
        concept_id="conc.thread_vs_async",
        card_type="feynman",
        bloom_level=2,
        prompt=(
            "5 YoE Interview Favorite: Simple Roman Hinglish mein difference batao — kab `asyncio`, "
            "kab `ThreadPoolExecutor`, aur kab `ProcessPoolExecutor` choose karoge? Python GIL ismein "
            "kahan matter karta hai aur kahan nahi?"
        ),
        hint_1="I/O wait ke time CPU idle hota hai vs image/JSON/ML compute ke time CPU busy hota hai.",
        hint_2="GIL sirf Python bytecode CPU execution ko serialize karta hai; blocking I/O aur C extensions GIL release kar dete hain.",
        expected_points=(
            "Asyncio for thousands of concurrent network I/O tasks with low memory overhead",
            "Threads for blocking sync I/O libraries when concurrency is moderate (I/O releases GIL)",
            "Multiprocessing for CPU-bound Python work to bypass GIL across cores",
            "Trade-off: processes have IPC/serialization & memory overhead",
        ),
        memory_trick="I/O hazaaron = Asyncio, Sync library = Thread, Heavy math/CPU = Process (separate kitchen, separate GIL)!",
        mental_model="Match concurrency model to bottleneck: I/O-bound scales with async/threads, CPU-bound requires multiple processes or native extensions.",
    ),
    CardSeed(
        concept_id="conc.locks_deadlocks",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Wallet transfer service mein Thread A `lock(user_1)` ke baad `lock(user_2)` leta hai, aur "
            "Thread B `lock(user_2)` ke baad `lock(user_1)`. Production mein deadlock kyun hota hai "
            "aur isko permanently prevent karne ka cleanest 5-YoE pattern kya hai?"
        ),
        hint_1="Deadlock ke 4 Coffman conditions mein se sabse aasaan kaunsa break karna hota hai?",
        hint_2="Circular wait break karne ke liye dono threads locks ko hamesha canonical ascending order (min_id -> max_id) mein acquire karte hain.",
        expected_points=(
            "Circular wait between opposing lock acquisition orders causes deadlock",
            "Break circular wait by canonical lock ordering (e.g. sort by account_id)",
            "Keep critical sections short (never do network I/O while holding a lock)",
            "Add bounded lock timeouts + deadlock metrics/alerts as defense-in-depth",
        ),
        memory_trick="Chhota ID pehle, bada ID baad mein — lock order fix toh circular wait kabhi banega hi nahi!",
        mental_model="Enforce a global lock hierarchy and never hold locks across unbounded I/O.",
    ),
    CardSeed(
        concept_id="conc.memory_model",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "Multi-threaded counter mein `count += 1` without lock chal raha hai aur 2 threads 10,000 "
            "increments karte hain, par final value 20,000 se kam aati hai. Under the hood ye race "
            "condition kyun hoti hai aur atomicity + visibility kaise guarantee karte hain?"
        ),
        hint_1="`count += 1` CPU/bytecode level pe ek operation hai ya teen steps?",
        hint_2="Read-Modify-Write atomic nahi hota; beech mein context switch ya stale L1/L2 CPU cache se lost update ho jaata hai.",
        expected_points=(
            "Increment is 3 steps: Load, Add, Store (non-atomic read-modify-write)",
            "Interleaving causes lost updates; CPU caches can hide writes without memory barriers",
            "Fix with mutex/lock, atomic CAS instruction, or message passing (no shared mutable state)",
            "5 YoE angle: prefer thread-local accumulation or lock-free atomics to avoid hot lock contention",
        ),
        memory_trick="Load-Add-Store = 3 kadam — agar do log same board pe bina baari ke number update karein, ek ka update gayab!",
        mental_model="Shared mutable state requires explicit synchronization (locks or atomic CAS) for both atomicity and memory visibility.",
    ),
    CardSeed(
        concept_id="conc.backpressure",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Tumhara API producer 5,000 events/sec push kar raha hai ek in-memory `queue.Queue()` (maxsize=0) "
            "mein, par DB consumer sirf 1,000/sec process kar sakta hai. 10 minute baad pod OOMKill ho jaata "
            "hai. Backpressure design kaise karoge?"
        ),
        hint_1="Unbounded queue mein memory kab rukti hai jab producer consumer se fast ho?",
        hint_2="Bounded queue (`maxsize=N`) lagao aur jab full ho tab decide karo: block producer, drop/sample, ya HTTP 429 load-shed karo.",
        expected_points=(
            "Unbounded queue grows until OOM when arrival rate exceeds service rate",
            "Use bounded queue with explicit maxsize to cap memory",
            "Apply backpressure policy: return HTTP 429 / Retry-After, block upstream, or spill to durable queue",
            "Track queue depth and drop/reject counters as leading saturation alerts",
        ),
        memory_trick="Tanki mein overflow pipe (bounded queue) nahi lagayi toh ghar doobega (OOM) — 429 bol ke nalka dheema karo!",
        mental_model="Every queue in production must be bounded with an explicit load-shedding or backpressure strategy.",
    ),
    # 2. Distributed Systems
    CardSeed(
        concept_id="dist.idempotency",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Payment API mein client timeout hone pe retry karta hai. Duplicate charge rokne ke liye "
            "idempotency key sirf Redis mein 5-min TTL ke saath rakhna kyun risky hai? 5-YoE "
            "production-safe idempotency design kya hoga?"
        ),
        hint_1="Agar Redis evict/restart ho jaye ya payment DB commit ho jaaye aur Redis write fail ho jaye, tab kya hoga?",
        hint_2="Idempotency key aur business write (ledger/order) ko SAME DB transaction + UNIQUE constraint mein commit karo.",
        expected_points=(
            "Redis TTL expiry or restart loses key, allowing duplicate charge on late retry",
            "Separate Redis + DB write creates non-atomic dual-write gap",
            "Store idempotency_key with UNIQUE constraint in same ACID DB transaction as payment/order",
            "Handle in-flight concurrent duplicate requests (lock/status=IN_PROGRESS) and return cached response",
        ),
        memory_trick="Idempotency = Ek hi ticket number pe ek hi seat — ticket aur seat dono EK hi register (DB txn) mein lock hone chahiye!",
        mental_model="True idempotency requires persisting the client key atomically alongside the state mutation.",
    ),
    CardSeed(
        concept_id="dist.retries_jitter",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Downstream service 2 second ke liye slow hui, aur saare 50 API pods ne turant 3 baar "
            "fixed 1s delay pe retry kiya — downstream completely crash ho gayi. Ye retry storm "
            "kyun bana aur isko rokne ke 3 concrete controls kya hain?"
        ),
        hint_1="Jab 50 pods ek hi exact second pe retry karte hain aur error 400 vs 503 distinguish nahi karte, kya hota hai?",
        hint_2="Exponential backoff + Full Jitter traffic spread karta hai; Retry Budget + sirf retryable errors (429/503/timeout) amplification rokte hain.",
        expected_points=(
            "Fixed synchronized retries create thundering herd multiplying traffic 3x-4x on struggling service",
            "Use exponential backoff with random jitter (Full/Decorrelated Jitter) + max cap",
            "Retry ONLY idempotent operations and transient errors (never 400/401/403)",
            "Enforce per-client retry budgets / circuit breakers to cap amplification",
        ),
        memory_trick="Sab ek saath darwaza khatkhatayenge toh darwaza tootega — Jitter se alag-alag time pe knock karo!",
        mental_model="Retries without jitter, idempotency, and retry budgets turn minor blips into self-inflicted DDoS.",
    ),
    CardSeed(
        concept_id="dist.cap_pacelc",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Junior bolta hai 'CAP mein hum CA system bana sakte hain'. 5 YoE engineer ke hisaab se "
            "ye statement kyun galat hai, aur PACELC normal (no-partition) operation ke baare mein "
            "kya extra insight deta hai?"
        ),
        hint_1="Distributed network mein kya hum network partitions (P) ko 100% prevent kar sakte hain?",
        hint_2="Partition unavoidable hai (so CP vs AP); aur PACELC bolta hai Else (normal time) mein bhi Latency vs Consistency choose karni padti hai.",
        expected_points=(
            "Network partitions are inevitable in distributed systems, so 'CA' only applies to single-node systems",
            "During partition (P), choose Consistency (reject/stall writes) or Availability (serve possibly stale data)",
            "PACELC: Else (no partition), trade off Latency vs Consistency (sync vs async replication)",
            "Real examples: bank ledger -> PC/EC; social feed/cache -> PA/EL",
        ),
        memory_trick="CAP = Jab phone signal katega (P), Sach (C) bologe ya Jaldi jawab (A)? PACELC = Signal full hone pe bhi Speed (L) vs Sach (C)!",
        mental_model="You cannot opt out of network partitions; design explicitly for both partition behavior and normal-case latency vs consistency.",
    ),
    CardSeed(
        concept_id="dist.consensus_raft",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "5-node cluster mein network split ho gaya: 2 nodes ek side (purana leader wahan hai) aur "
            "3 nodes doosri side. Raft/quorum split-brain writes ko kaise rokta hai?"
        ),
        hint_1="N=5 nodes ke cluster mein write commit karne ke liye kam se kam kitne nodes ka ack chahiye?",
        hint_2="Majority quorum (N/2 + 1 = 3) sirf ek side ke paas ho sakta hai; naya leader higher term number ke saath purane leader ko step down karata hai.",
        expected_points=(
            "Quorum requires strict majority (N/2 + 1 = 3 out of 5), so at most one partition can elect/commit",
            "Minority side (2 nodes) cannot commit new writes, preventing split-brain",
            "Monotonically increasing Raft term numbers fence out stale leaders once network heals",
            "Even-sized clusters (e.g. 4) give no extra fault tolerance over 3 — always prefer odd sizes (3, 5)",
        ),
        memory_trick="Parliament Majority Rule: 5 mein se 3 vote chahiye bill pass karne ko — 2 log akele kanoon nahi bana sakte!",
        mental_model="Odd-sized majority quorums plus monotonic term numbers guarantee at most one active leader at a time.",
    ),
    CardSeed(
        concept_id="dist.outbox_saga",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Order service pehle Postgres mein order save karti hai, phir next line pe `kafka.publish(order_created)` "
            "call karti hai. Process DB commit ke turant baad crash ho gaya — Kafka event gayab! "
            "Transactional Outbox pattern isko kaise solve karta hai aur consumer side kya chahiye?"
        ),
        hint_1="DB aur Kafka ke beech distributed 2PC ki jagah ek hi DB transaction mein kya likh sakte hain?",
        hint_2="Same DB transaction mein `orders` + `outbox_events` insert karo; background relay/CDC outbox ko Kafka bhejega (at-least-once).",
        expected_points=(
            "Dual-write (DB + broker) has a crash window causing lost events or phantom events",
            "Transactional Outbox writes domain row + outbox event row in ONE atomic DB transaction",
            "Background poller or CDC (Debezium) publishes outbox rows to Kafka/broker with at-least-once delivery",
            "Downstream consumers MUST be idempotent to handle duplicate relays",
        ),
        memory_trick="Outbox = Letter aur receipt dono EK hi lifafe (DB txn) mein daalo; postman (relay/CDC) baad mein guaranteed deliver kar dega!",
        mental_model="Replace non-atomic dual writes with Transactional Outbox + idempotent consumers.",
    ),
    CardSeed(
        concept_id="dist.distributed_locks",
        card_type="edge_case",
        bloom_level=4,
        prompt=(
            "Worker A ne Redis distributed lock liya 10s TTL ke saath. Worker A 12s ke GC pause mein "
            "chala gaya, TTL expire hua, Worker B ko lock mil gaya. Ab Worker A jaag kar storage pe "
            "overwrite kar deta hai! Fencing token isko kaise rokta hai?"
        ),
        hint_1="Lock expire hone ke baad Worker A ko khud nahi pata ki uska lock ja chuka hai — kis layer ko stale write reject karna hoga?",
        hint_2="Lock service har lock grant pe monotonically increasing fencing token (e.g. 33, 34) deti hai; storage layer lower token waala write reject kar deta hai.",
        expected_points=(
            "Process pauses (GC/network delay) outlive TTL so two workers believe they hold the lock",
            "Lock service issues monotonically increasing fencing token on each acquisition",
            "Storage/DB checks token > last_seen_token and rejects stale writes from Worker A",
            "Without storage-side fencing, Redis TTL locks are advisory (best-effort), not strictly safe",
        ),
        memory_trick="Fencing Token = Hotel room ka naya keycard version — purana guest (v33) aaye toh darwaza (DB) sirf v34 ko hi andar jaane dega!",
        mental_model="Distributed locks without storage-validated fencing tokens cannot prevent stale writes after process pauses.",
    ),
    # 3. Database Internals
    CardSeed(
        concept_id="db.btree_indexes",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Orders table pe composite B-Tree index `(status, created_at)` bana hai. Query A filter "
            "karti hai `WHERE created_at > '2026-01-01'` (bina `status`), aur Query B filter karti hai "
            "`WHERE status = 'PAID' AND created_at > '2026-01-01'`. Kaunsi index use karegi aur kyun?"
        ),
        hint_1="Phone directory mein agar entries `(LastName, FirstName)` se sorted hon, toh sirf `FirstName` se bina poora book padhe dhoondh sakte ho?",
        hint_2="B-Tree composite index leftmost prefix rule follow karta hai: Equality columns pehle, Range column baad mein.",
        expected_points=(
            "Query B uses the composite index cleanly (equality on leftmost col status + range on created_at)",
            "Query A skips leftmost column so B-Tree cannot do a narrow index range scan (falls back to seq/full scan)",
            "Equality-before-Range rule (ESR: Equality, Sort, Range) for composite index column order",
            "5 YoE trade-off: extra indexes speed reads but slow writes and bloat WAL/vacuum",
        ),
        memory_trick="Phonebook Rule (Leftmost Prefix): Surname (col 1) ke bina sirf First Name (col 2) dhoondhne mein poori kitaab palatni padegi!",
        mental_model="Order composite B-Tree index columns Equality -> Sort -> Range, and justify every index against write amplification.",
    ),
    CardSeed(
        concept_id="db.wal_durability",
        card_type="feynman",
        bloom_level=2,
        prompt=(
            "Intern-simple Roman Hinglish mein batao: Postgres/SQLite direct random data pages disk pe "
            "likhne ke bajay pehle Write-Ahead Log (WAL) mein kyun likhta hai? Crash ke baad recovery "
            "kaise hoti hai?"
        ),
        hint_1="Random disk writes vs sequential append-only log writes mein speed aur crash-safety ka kya farq hai?",
        hint_2="WAL sequential append + fsync fast hota hai; commit ke baad power cut ho toh DB restart pe WAL replay karke dirty pages rebuild kar leta hai.",
        expected_points=(
            "Sequential append to WAL is much faster than random B-Tree page writes",
            "WAL is fsynced before COMMIT returns, guaranteeing Durability (D in ACID)",
            "On crash, DB replays committed WAL records from last checkpoint to recover state",
            "Checkpoints flush dirty pages periodically to bound WAL size and recovery time",
        ),
        memory_trick="WAL = Dukandaar ki kacchi diary — pehle diary mein entry (append), shaam ko aaram se bada khata (data pages) update!",
        mental_model="Write-Ahead Logging turns random durability writes into fast sequential appends with deterministic crash replay.",
    ),
    CardSeed(
        concept_id="db.mvcc_isolation",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Hospital on-call table mein rule hai: kam se kam 1 doctor on-call rehna chahiye. Abhi "
            "2 doctors on-call hain. Dono ek hi time pe Postgres `REPEATABLE READ` mein check karte hain "
            "`COUNT(*) >= 2` aur khud ko off-call update kar dete hain — 0 doctors bache! Ye anomaly "
            "kya hai aur fix ke 2 options (trade-offs ke saath) kya hain?"
        ),
        hint_1="Dono transactions alag-alag rows update kar rahe hain, toh row-level write-write conflict trigger hua kya?",
        hint_2="Ye Write Skew hai (Snapshot Isolation allows disjoint row writes). Fix: `SELECT ... FOR UPDATE` ya `SERIALIZABLE` (SSI + retry loop).",
        expected_points=(
            "Anomaly is Write Skew under MVCC Snapshot Isolation (Postgres Repeatable Read)",
            "Both txns read same snapshot and update different rows so no direct write-write conflict occurs",
            "Fix 1: Pessimistic locking (`SELECT ... FOR UPDATE` on rows or parent shift row) — lower retries, higher lock contention",
            "Fix 2: `SERIALIZABLE` isolation (SSI) — catches skew with serialization error (40001), requires app retry loop",
        ),
        memory_trick="Write Skew = Do roommates ne fridge dekha (2 doodh packets), dono ne apna-apna 1 packet le liya — fridge khaali!",
        mental_model="Snapshot Isolation prevents dirty/non-repeatable reads, NOT write skew across multiple rows; use explicit locks or SSI + retries.",
    ),
    CardSeed(
        concept_id="db.query_plans",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "Production API slow hai aur `EXPLAIN (ANALYZE, BUFFERS)` dikha raha hai: `Seq Scan` on "
            "5M rows, estimated rows=100 vs actual rows=800,000, aur shared buffers read sky-high. "
            "Ek 5-YoE engineer isko step-by-step kaise diagnose karega?"
        ),
        hint_1="Planner ne 100 rows estimate kiye jabki actual 800k the — planner kis metadata pe rely karta hai?",
        hint_2="Stale table statistics (`ANALYZE`), missing/unusable index (e.g. function wrapping column `LOWER(email)`), ya implicit type cast check karo.",
        expected_points=(
            "Huge gap between estimated vs actual rows signals stale planner stats (run ANALYZE / check autovacuum)",
            "Check non-sargable predicates (functions on indexed column, leading wildcard LIKE, type mismatch)",
            "Inspect BUFFERS (shared hit vs read) to separate CPU/index misses from cold disk I/O",
            "Verify query isn't also part of an N+1 loop from ORM layer",
        ),
        memory_trick="Estimated vs Actual mismatch = Purana Google Maps traffic data — pehle `ANALYZE` se stats refresh karo, phir index/predicate check karo!",
        mental_model="Always run EXPLAIN (ANALYZE, BUFFERS) and check row-estimate accuracy plus predicate sargability before adding indexes.",
    ),
    CardSeed(
        concept_id="db.connection_pooling",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "20 microservices pods deploy kiye, har pod ka SQLAlchemy pool size 50 hai — Postgres max_connections "
            "hit ho gaya aur DB CPU 100% pe thrash kar raha hai. Pool size kaise calculate karte hain "
            "aur PgBouncer transaction pooling kahan help karta hai?"
        ),
        hint_1="20 pods x 50 connections = 1,000 DB connections! Kya 1,000 active connections DB ko fast banate hain ya slow?",
        hint_2="Too many DB connections cause RAM bloat & context-switching thrash; PgBouncer multiplexes app conns onto a small pool of real DB conns.",
        expected_points=(
            "Total connections = pods * pool_size can easily exceed Postgres limits and cause context-switch thrashing",
            "Keep active DB connections small (often ~2x-4x DB CPU cores) and use PgBouncer in transaction pooling mode",
            "Never hold a DB connection open while making slow external HTTP calls",
            "Set strict pool acquire timeouts so requests fail fast instead of piling up",
        ),
        memory_trick="DB Connections = Checkout Counters — 1,000 log ek saath counter pe ghusenge toh billing slow hogi; chhota pool + PgBouncer line manager rakho!",
        mental_model="Bound total cluster-wide DB connections and keep transactions short so connections never wait on external I/O.",
    ),
    CardSeed(
        concept_id="db.sharding_replication",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "User ne apna profile update kiya (primary DB pe write hua), page reload hua aur purana "
            "naam dikha (read replica se read hua). Ye kaunsa bug hai, aur agar table shard karni "
            "pade toh `created_at` shard key kyun bura choice hai?"
        ),
        hint_1="Async replication mein primary se replica tak data pahunchne mein thoda delay hota hai.",
        hint_2="Read-your-own-writes violation due to replication lag; `created_at` monotonic hai toh saare naye writes ek hi hot shard pe girenge.",
        expected_points=(
            "Replication lag causes read-your-own-writes inconsistency on async read replicas",
            "Mitigate by routing recent writer reads to primary (sticky window), session LSN/token, or returning updated payload",
            "Monotonic shard key (created_at / auto-increment) creates a hot write shard",
            "Choose high-cardinality shard key aligned with primary access pattern (e.g. tenant_id/user_id) while planning for celebrity hot keys",
        ),
        memory_trick="Async Replica = Photocopy machine mein 1 sec delay; Timestamp Shard Key = Saare naye customers ek hi counter pe bheed!",
        mental_model="Design explicitly for replication lag (read-your-writes) and pick shard keys that spread both writes and access patterns.",
    ),
    # 4. System Design & Scale
    CardSeed(
        concept_id="sys.caching_stampede",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Homepage trending feed ka Redis key 10k RPS pe serve ho raha tha. Jaise hi 60s TTL expire "
            "hua, 5,000 concurrent requests direct DB pe toot padi aur DB down ho gaya! Is cache "
            "stampede ko rokne ke 3 Senior SWE techniques batao."
        ),
        hint_1="Sab 5,000 requests ko DB query karne ki zaroorat hai ya sirf EK request cache refill kare?",
        hint_2="Request coalescing (singleflight/mutex lock), TTL jitter + probabilistic early refresh, aur stale-while-revalidate stampede rokte hain.",
        expected_points=(
            "Cache stampede / thundering herd occurs when hot key expires under high concurrency",
            "Singleflight / per-key lock lets 1 request recompute while others wait or serve stale",
            "Serve stale-while-revalidate or trigger background refresh before hard TTL expiry",
            "Add random TTL jitter so bulk keys don't expire at the exact same second",
        ),
        memory_trick="Cache Stampede = Chai khatam hote hi 50 log kitchen mein ghus gaye — EK banda (singleflight) chai laayega, baaki wait karenge!",
        mental_model="Protect hot cache keys with singleflight coalescing, stale-while-revalidate, and jittered TTLs.",
    ),
    CardSeed(
        concept_id="sys.rate_limiting",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Fixed Window rate limiter (100 req/min) mein user `00:59` pe 100 requests aur `01:01` pe "
            "100 requests bhej kar 2 second mein 200 requests maar deta hai! Token Bucket ya Sliding "
            "Window isko kaise fix karta hai, aur distributed Redis limiter atomic kaise banate hain?"
        ),
        hint_1="Fixed window boundary burst problem kyun hota hai, aur Redis mein GET + INCR alag-alag karne pe race condition kyun aati hai?",
        hint_2="Sliding Window Log/Counter boundary burst rokta hai; Token Bucket smooth refill + controlled burst deta hai; Redis Lua script check-and-decrement ko atomic banata hai.",
        expected_points=(
            "Fixed window allows 2x burst right across minute boundaries",
            "Token Bucket (burst capacity + steady refill) or Sliding Window Counter prevents boundary double-burst",
            "Use Redis Lua script (single-threaded atomic execution) instead of non-atomic GET then SET",
            "5 YoE prod call: decide fail-open vs fail-closed if Redis is down, and return 429 + Retry-After header",
        ),
        memory_trick="Fixed Window = 11:59 aur 12:01 pe do baar free buffet! Token Bucket + Redis Lua = Ek atomic token machine!",
        mental_model="Use Token Bucket or Sliding Window Counter with atomic Redis Lua scripts and an explicit Redis-down policy.",
    ),
    CardSeed(
        concept_id="sys.queues_streams",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "5 YoE Architecture Decision: Kab RabbitMQ/SQS (message queue) use karoge aur kab Kafka "
            "(distributed event log)? Agar order events same user ke liye strict sequence mein chahiye, "
            "Kafka mein kya design karoge?"
        ),
        hint_1="Queue mein message consume hone ke baad kya hota hai vs Kafka log mein?",
        hint_2="Kafka messages retain karta hai for replay & multiple consumer groups; ordering sirf SINGLE partition ke andar guaranteed hoti hai (partition key = user_id/order_id).",
        expected_points=(
            "Queues (SQS/RabbitMQ) excel at competing task workers, per-message ack/retry, and DLQs",
            "Event logs (Kafka) excel at high-throughput streams, event replay, and multiple independent consumer groups",
            "Kafka guarantees ordering ONLY within a partition -> key messages by entity_id (e.g. order_id)",
            "Watch out for poison pills (blocking a partition) and hot partition keys",
        ),
        memory_trick="Queue = To-do chit (kaam khatam toh faad do); Kafka = CCTV recording (multiple teams replay kar sakti hain, per-lane order fixed)!",
        mental_model="Pick queues for work distribution and logs for replayable multi-consumer event streams; partition by ordering key.",
    ),
    CardSeed(
        concept_id="sys.load_balancing",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "L4 vs L7 Load Balancer mein basic farq kya hai? Aur ek subtle prod trap: agar service ke "
            "`/health` endpoint mein `SELECT 1` DB check daal diya, toh DB blip pe poora fleet kyun "
            "restart storm mein phas jaata hai?"
        ),
        hint_1="Liveness probe fail hone pe orchestrator (Kubernetes) pod ke saath kya karta hai?",
        hint_2="Liveness probe sirf process alive check kare; external DB check liveness mein daalne se DB blip pe saare healthy pods kill-restart loop mein chale jaate hain.",
        expected_points=(
            "L4 routes at TCP/UDP level (fast, packet/connection based); L7 inspects HTTP path/headers/cookies",
            "Separate liveness (is process stuck?) from readiness (can it serve traffic?)",
            "Putting downstream DB checks in liveness causes cascading pod restarts during DB blips",
            "Use least-connections / EWMA when request latencies vary widely",
        ),
        memory_trick="Liveness = Pulse check (zinda hai?), Readiness = Shop open hai? Supplier late ho toh dukan tod (restart) mat do!",
        mental_model="Keep liveness probes dependency-free and use L7 routing when HTTP-aware traffic shaping is needed.",
    ),
    CardSeed(
        concept_id="sys.consistent_hashing",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Cache cluster mein `hash(key) % N` use kar rahe the. 10 nodes mein se 1 node crash hua "
            "(N=9 ho gaya) aur ~90% cache miss storm aa gaya! Consistent Hashing aur Virtual Nodes "
            "isko kaise fix karte hain?"
        ),
        hint_1="Modulo `N` change hone pe kitni keys ka bucket badalta hai vs hash ring pe sirf neighbor ka?",
        hint_2="Hash ring pe node hatne se sirf ~1/N keys next clockwise node pe shift hoti hain; virtual nodes uneven arc sizes smooth karte hain.",
        expected_points=(
            "hash(key) % N remaps almost all keys when N changes, causing massive cache miss storm",
            "Consistent hashing places nodes and keys on a ring so adding/removing a node remaps only ~K/N keys",
            "Virtual nodes (multiple positions per physical node) reduce variance and prevent hot nodes",
            "Supports weighted nodes (beefier machine gets more virtual nodes)",
        ),
        memory_trick="Ring Pe Musical Chairs: Ek kursi hati toh sirf uske bagal waale shift honge, poora kamra nahi hilega!",
        mental_model="Consistent hashing with virtual nodes minimizes key movement and balances load across dynamic clusters.",
    ),
    CardSeed(
        concept_id="sys.observability",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Dashboard dikha raha hai 'Average API latency = 45ms', par 10% enterprise users complain "
            "kar rahe hain ki app 4 second hang hota hai. Average kyun jhooth bolta hai, aur Prometheus "
            "metrics mein `user_id` label daalna kyun dangerous hai?"
        ),
        hint_1="Outliers average mein dab jaate hain (tail latency), aur unbounded metric labels time-series DB ke saath kya karte hain?",
        hint_2="p95/p99 percentiles tail pain dikhate hain; `user_id` metric label high-cardinality explosion karke Prometheus OOM kar deta hai (logs/traces mein rakho).",
        expected_points=(
            "Averages hide tail latency; always monitor p95/p99 histograms (RED: Rate, Errors, Duration)",
            "High-cardinality labels (user_id, request_id) explode Prometheus time-series memory (OOM)",
            "Keep metrics low-cardinality (route, status_class) and put user_id/trace_id in structured logs & distributed traces",
            "Propagate correlation/trace IDs across service boundaries",
        ),
        memory_trick="Average = Bill Gates aur 9 interns ka avg net worth! Tail dekhna hai toh p99 dekho, aur `user_id` logs mein daalo, metrics labels mein nahi!",
        mental_model="Alert on p95/p99 latency and error rates with bounded-cardinality metrics, then drill down via trace-linked logs.",
    ),
    # 5. Clean Architecture & APIs
    CardSeed(
        concept_id="arch.boundaries_di",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Billing calculation function ke andar directly Stripe SDK aur Postgres cursor hardcoded hai. "
            "Unit test likhna nightmare ban gaya hai. Dependency Inversion aur narrow Protocol/Interface "
            "isko kaise clean banate hain?"
        ),
        hint_1="Core business logic ko concrete Stripe/SQL client ke baare mein jaanna zaroori hai ya sirf ek chhote contract (Protocol) ke baare mein?",
        hint_2="Dependencies constructor se inject karo against a minimal Protocol (`PaymentGateway`, `OrderRepo`), taaki core logic pure & fast testable rahe.",
        expected_points=(
            "Hardcoded I/O inside domain logic couples business rules to vendor SDKs and slows tests",
            "Define narrow interfaces/Protocols owned by the domain layer (Dependency Inversion)",
            "Inject concrete adapters at composition root; pass simple in-memory fakes in tests",
            "Avoid over-abstraction: introduce interfaces at real I/O or volatility boundaries",
        ),
        memory_trick="Wall Socket Principle: Phone charger direct deewar ke taar mein solder nahi hota — plug (interface) rakho, source badalna aasaan!",
        mental_model="Keep domain logic pure by injecting narrow interfaces at I/O boundaries.",
    ),
    CardSeed(
        concept_id="arch.api_contracts",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Activity feed API `LIMIT 20 OFFSET 100000` use kar rahi hai. Users ko duplicate/missing "
            "items dikh rahe hain aur page 5000 super slow hai. Keyset/Cursor pagination isko kaise "
            "fix karta hai?"
        ),
        hint_1="DB `OFFSET 100000` ko execute karne ke liye pehle kitni rows scan/discard karta hai, aur naye inserts se offset kyun shift hota hai?",
        hint_2="Cursor pagination `WHERE (created_at, id) < (last_ts, last_id) ORDER BY created_at DESC, id DESC LIMIT 20` index seek se O(log N) deta hai aur drift rokta hai.",
        expected_points=(
            "Deep OFFSET scans and discards N rows (O(N) slowdown) and drifts when rows are inserted/deleted",
            "Cursor/keyset pagination seeks directly via composite index on `(sort_col, tie_breaker_id)`",
            "Include deterministic tie-breaker (id) so rows with equal timestamps aren't skipped",
            "Trade-off: cannot jump directly to arbitrary page 47, ideal for infinite feeds/APIs",
        ),
        memory_trick="OFFSET = Har baar page 1 se ginti shuru karna; Cursor = Bookmark rakh ke seedha wahin se aage padhna!",
        mental_model="Use composite keyset/cursor pagination for scalable, drift-free feeds and reserve OFFSET for small bounded tables.",
    ),
    CardSeed(
        concept_id="arch.error_taxonomy",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "API handler mein `except Exception: return 500` har jagah laga hai, aur background worker "
            "validation errors ko bhi 5 baar retry kar raha hai. Ek clean Senior SWE error taxonomy "
            "kaise design karoge?"
        ),
        hint_1="Validation error (client ki galti) vs downstream timeout (transient) ko same tareeke se treat karna chahiye kya?",
        hint_2="Errors ko classify karo: Terminal/Client (4xx, no retry) vs Transient/Dependency (5xx/429, retryable with backoff), structured error codes, zero raw stack trace leak.",
        expected_points=(
            "Separate domain/client errors (4xx, non-retryable) from transient infra errors (5xx/timeout, retryable)",
            "Never blindly retry terminal errors (wastes capacity and delays DLQ visibility)",
            "Return consistent machine-readable error codes without leaking internal stack traces/secrets",
            "Log full context with correlation ID server-side at the boundary (don't log+rethrow 5 times)",
        ),
        memory_trick="Doctor Triage: Permanent allergy (4xx) pe same dawai 5 baar mat do; temporary fever (5xx) pe backoff ke saath retry karo!",
        mental_model="Make retryability a first-class property of your error taxonomy and handle translation cleanly at service boundaries.",
    ),
    CardSeed(
        concept_id="arch.state_machines",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Order table mein 4 boolean columns hain: `is_paid`, `is_shipped`, `is_cancelled`, `is_refunded`. "
            "Prod mein bug aaya: ek order `is_shipped=True` aur `is_cancelled=True` dono ho gaya! "
            "Is class of bugs ko structural design se kaise khatam karoge?"
        ),
        hint_1="4 booleans ke 16 combinations bante hain — unmein se kitne valid hain?",
        hint_2="Explicit `status` enum + allowed transition table + optimistic locking (`WHERE id=? AND status=?`) illegal states ko impossible bana dete hain.",
        expected_points=(
            "Multiple booleans create 2^N combinations where many states are illegal/contradictory",
            "Replace with single explicit state enum + centralized transition table",
            "Enforce atomic guarded transitions in DB (`UPDATE ... WHERE id=? AND status='PAID'`)",
            "Log state transition audit history for debugging and idempotency",
        ),
        memory_trick="4 Switches = 16 galat combos; Ek Gear Shift (State Machine) = Ek waqt mein ek hi valid gear!",
        mental_model="Make illegal states unrepresentable using explicit state machines and guarded atomic transitions.",
    ),
    CardSeed(
        concept_id="arch.migrations",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Zero-downtime rolling deploy mein 10M-row table ka column `full_name` rename karke `display_name` "
            "karna hai. Agar ek hi migration mein `ALTER TABLE RENAME COLUMN` kar diya, kya tootega? "
            "Expand-and-Contract steps batao."
        ),
        hint_1="Rolling deploy ke dauran purana app code aur naya app code ek saath kuch minutes tak live rehte hain.",
        hint_2="Purana pod `full_name` query karega aur crash hoga! Expand (add `display_name`) -> Dual-write + Backfill -> Switch reads -> Contract (drop `full_name`).",
        expected_points=(
            "Direct rename/drop breaks running old pods during rolling deployment and can lock large tables",
            "Phase 1 Expand: add nullable `display_name` column (metadata-only, non-blocking)",
            "Phase 2 Migrate: dual-write both columns + batched backfill of historical rows",
            "Phase 3 Contract: switch reads to `display_name`, stop writing old column, then drop old column in later deploy",
        ),
        memory_trick="Pul (Bridge) Badalna: Pehle naya pul banao (Expand), traffic shift karo (Dual-write/Switch), tab purana todo (Contract)!",
        mental_model="Always keep database schemas backward-compatible with at least N-1 application version via Expand-and-Contract.",
    ),
    # 6. Testing & Verification
    CardSeed(
        concept_id="test.mock_boundaries",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Team ne har internal helper function ko `unittest.mock.patch` kar rakha hai. Refactor karte "
            "hi 40 tests red ho gaye jabki behavior bilkul sahi tha — par ek real SQL bug miss ho gaya! "
            "Mocking ka 5-YoE rule of thumb kya hai?"
        ),
        hint_1="Tests ko implementation steps verify karne chahiye ya observable behavior/outputs?",
        hint_2="Sirf external I/O boundaries (third-party HTTP, clock, payment API) mock/fake karo; internal collaborators ko real chalne do aur behavior assert karo.",
        expected_points=(
            "Mocking internal methods couples tests to implementation details (brittle on refactor)",
            "Mocks can lie when real dependency behavior drifts (missed SQL bug)",
            "Mock/fake only true external I/O boundaries (HTTP APIs, clock, payment gateway); test real domain & SQLite/test DB",
            "Assert observable outcomes/state changes rather than internal call counts",
        ),
        memory_trick="Mock the Border, Not the Citizens — sirf bahar ke border (network/3rd-party) pe fake rakho, andar ka code asli chalne do!",
        mental_model="Test observable behavior with real local components and reserve fakes/mocks for external I/O boundaries.",
    ),
    CardSeed(
        concept_id="test.contract_tests",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Orders service ne apna JSON field `amount_cents` ko `amount` string mein badal diya. "
            "Dono services ke unit tests green the, par production mein Billing crash ho gayi! "
            "Contract tests isko bina heavy E2E environment ke CI mein kaise pakadte hain?"
        ),
        hint_1="Unit tests mocked payload pe chale — producer aur consumer ka shared schema kisne verify kiya?",
        hint_2="Consumer-driven contract tests / shared OpenAPI or JSON Schema validation CI mein producer ke real response ko consumer expectations ke against verify karte hain.",
        expected_points=(
            "Unit tests with hardcoded mocks hide schema drift between producer and consumer",
            "Contract tests verify producer outputs against shared schema (OpenAPI/Protobuf/JSON Schema) or consumer expectations (Pact)",
            "Fast, deterministic CI feedback without flaky full-stack staging E2E environments",
            "Enforce backward-compatibility checks (no silent field renames or type changes)",
        ),
        memory_trick="Mock = Apne khud ke paper pe sign karna; Contract Test = Dono parties ka ek hi stamp paper verify hona!",
        mental_model="Use automated schema/contract tests in CI to catch cross-service payload drift before merge.",
    ),
    CardSeed(
        concept_id="test.property_hypothesis",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Serializer/parser ya FSRS scheduler ke liye 3 example-based tests likhne ke bajay "
            "Property-Based Testing (Hypothesis) kya extra pakadta hai? 2 concrete invariants ke "
            "example do."
        ),
        hint_1="Human developers happy-path examples sochte hain — weird edge inputs (empty, Unicode, 0, NaN, boundaries) kaun generate karega?",
        hint_2="Property testing 100s of random edge cases generate karke universal invariants check karta hai aur failure ko minimal failing input pe shrink kar deta hai.",
        expected_points=(
            "Generates diverse edge cases humans forget (empty, boundary floats, Unicode, extreme sizes)",
            "Tests universal invariants: round-trip `decode(encode(x)) == x`, monotonicity, idempotency, bounds clamping",
            "Automatic shrinking isolates the smallest minimal counterexample for fast debugging",
            "Pairs best with example tests for critical algorithms, parsers, and state machines",
        ),
        memory_trick="Example test = 3 fixed sawaal; Property test = Examiner jo 200 alag numbers daal ke rule check kare aur sabse chhota counterexample dikhaye!",
        mental_model="Express core algorithm guarantees as invariants and let property-based testing hunt edge-case counterexamples.",
    ),
    CardSeed(
        concept_id="test.flaky_async",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "Async background worker ka test local Mac pe pass hota hai par CI mein 20% fail hota hai; "
            "test mein `time.sleep(0.2)` likha hai assertion se pehle. Ye flaky kyun hai aur "
            "100% deterministic fix kya hoga?"
        ),
        hint_1="CI runner pe CPU contention hone pe 0.2s fixed sleep ke andar background task finish hona guaranteed hai kya?",
        hint_2="Arbitrary `sleep` hatao; explicit `threading.Event` / `asyncio.Event` ya bounded wait-until helper + injected fake clock use karo.",
        expected_points=(
            "Fixed sleep races against OS/CI scheduling jitter (too short -> flaky, too long -> slow suite)",
            "Synchronize deterministically on an Event/Condition/Queue completion signal with a generous safety timeout",
            "Inject deterministic clock / scheduler instead of wall-clock sleeps for time-based logic",
            "Always cancel/await background tasks in teardown so state never leaks into the next test",
        ),
        memory_trick="`time.sleep()` in test = Andhere mein teer chalana; `Event.wait(timeout)` = Bell bajne ka exact wait!",
        mental_model="Synchronize async tests on explicit completion signals and injected clocks, never arbitrary sleeps.",
    ),
    CardSeed(
        concept_id="test.load_chaos",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Naya payment checkout service launch karne se pehle sirf functional QA pass hui hai. "
            "5 YoE readiness check mein tum kaunse 3 load/fault-injection scenarios test karoge?"
        ),
        hint_1="Sirf steady RPS check karna kaafi nahi — sudden spike, soak/memory leak, aur downstream slowness (grey failure) pe kya hoga?",
        hint_2="Test: (1) Peak + 2x spike load for p99/pool limits, (2) Soak test for memory/FD leaks, (3) Fault injection (downstream 5s hang/500s) for timeouts & circuit breakers.",
        expected_points=(
            "Peak + spike load test measuring p95/p99 latency, error rate, and DB/thread pool saturation",
            "Soak/endurance run to expose memory leaks, unbounded caches, and FD exhaustion",
            "Chaos/fault injection: slow downstream (hanging sockets) and 500s to validate timeouts, circuit breakers, and fallbacks",
            "Verify observability dashboards and alerts fire accurately during injected faults",
        ),
        memory_trick="Crash Test Dummy: Road pe utaarne se pehle Speed (Spike), Lambi Drive (Soak), aur Brake Fail (Fault Injection) teeno test karo!",
        mental_model="Verify tail latency, resource stability, and degraded-dependency behavior before production traffic hits.",
    ),
    # 7. Debugging & Reliability
    CardSeed(
        concept_id="ops.root_cause_5whys",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Production checkout 500 errors 15% pe jump ho gaye deploy ke 5 minute baad. Ek Junior "
            "turant logs mein 30 min tak deep-dive karne lagta hai. Ek 5 YoE Senior SWE ka first "
            "5-minute playbook kya hota hai?"
        ),
        hint_1="Incident ke time sabse pehli priority root-cause essay likhna hai ya customer pain rokna?",
        hint_2="Pehle mitigate (rollback / feature flag off) karke blast radius roko, evidence snapshot capture karo, phir blameless 5-Whys RCA + guardrail add karo.",
        expected_points=(
            "Mitigate first: rollback bad deploy or toggle feature flag to restore user SLO immediately",
            "Preserve diagnostic evidence (logs/metrics/heap/trace snapshot) before/during rollback",
            "Communicate crisp incident status (impact, mitigation ETA, owner)",
            "Post-incident blameless 5-Whys RCA targeting systemic guardrails (canary, test, alert), not blaming a person",
        ),
        memory_trick="Aag Lagi Ho Toh Pehle Paani Daalo (Rollback/Mitigate), Phir Jaanch (RCA) Karo ki Chingari Kahan Se Aayi!",
        mental_model="Stabilize user impact first, preserve evidence, then fix the systemic gap that allowed the failure.",
    ),
    CardSeed(
        concept_id="ops.profiling_memory",
        card_type="debug",
        bloom_level=3,
        prompt=(
            "Python worker service ka RSS memory har ghante 200 MB badhta hai aur 6 ghante mein OOMKill "
            "ho jaata hai. Bina guess-work ke leak source kaise isolate karoge?"
        ),
        hint_1="Guess karne ke bajay do timestamps ke beech heap allocations ka diff kaunsa built-in tool deta hai?",
        hint_2="`tracemalloc` snapshots compare karo (`compare_to`), unbounded dict/lru_cache/global list, cyclic references with `__del__`, ya unclosed file/socket descriptors check karo.",
        expected_points=(
            "Measure first using heap diffs (`tracemalloc` snapshot diff / memray) rather than guessing",
            "Check common culprits: unbounded in-memory caches/dicts, global lists, unclosed streams/FDs, large retained closures",
            "Check whether growth is Python heap vs native C-extension RSS (malloc fragmentation / buffers)",
            "Add RSS memory trend alert + bounded cache limits (`maxsize` / TTL) as permanent fix",
        ),
        memory_trick="Memory Leak = Tapakta Nal — andaza mat lagao, `tracemalloc` snapshot diff (before vs after) se exact line pakdo!",
        mental_model="Profile heap diffs before changing code; most production leaks are unbounded caches, retained references, or native buffers.",
    ),
    CardSeed(
        concept_id="ops.circuit_breakers",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Recommendation service hang ho gayi (response nahi de rahi, connection open rakha hai). "
            "Main API mein timeout set nahi tha, toh 2 minute mein poora checkout & login bhi down ho "
            "gaya! Timeouts, Bulkheads aur Circuit Breaker mil ke isko kaise rokte hain?"
        ),
        hint_1="Ek non-critical downstream hang hone se poora app ka thread/worker pool kyun exhaust ho gaya?",
        hint_2="Timeout hanging calls cut karta hai, Bulkhead worker pool isolate karta hai, aur Circuit Breaker repeated failures pe fast-fail + fallback deta hai.",
        expected_points=(
            "Missing timeout lets hanging downstream exhaust all shared worker threads/sockets (cascading failure)",
            "Per-call connect + read timeout bounds worst-case wait",
            "Bulkhead isolates critical paths (checkout) from non-critical pools (recommendations)",
            "Circuit Breaker opens on failure threshold, failing fast to graceful fallback and probing in half-open state",
        ),
        memory_trick="Ship Compartments (Bulkhead) + Fuse (Circuit Breaker): Ek room mein paani bhare toh poora jahaaz nahi doobna chahiye!",
        mental_model="Combine strict timeouts, bulkheads, and circuit breakers so non-critical dependencies can never sink critical paths.",
    ),
    CardSeed(
        concept_id="ops.graceful_shutdown",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "Har Kubernetes rolling deploy ke time 1–2% users ko `502 Bad Gateway` milta hai. "
            "Graceful shutdown sequence (SIGTERM -> Readiness -> Drain -> Exit) mein kya miss ho raha hai?"
        ),
        hint_1="SIGTERM aate hi agar server turant socket band kar de jabki Load Balancer endpoint list update karne mein 2–3s leta hai, kya hoga?",
        hint_2="SIGTERM pe readiness fail karo + short preStop/drain delay rakho taaki LB traffic bhejna band kare, in-flight requests finish karo, phir DB/queues flush karke exit karo.",
        expected_points=(
            "Race between pod SIGTERM and Load Balancer/kube-proxy removing pod from active endpoints causes 502s",
            "Mark readiness probe unhealthy immediately and wait brief preStop/drain window for LB propagation",
            "Stop accepting new requests while letting in-flight requests finish within terminationGracePeriodSeconds",
            "Close DB pools, flush telemetry/buffers, and cancel background tasks cleanly before exit",
        ),
        memory_trick="Dukan Band Karne Ka Rule: Pehle 'CLOSED' board lagao (Readiness), andar ke customers ko bill do (Drain), tab shutter girao (Exit)!",
        mental_model="Graceful shutdown coordinates load-balancer deregistration before closing listeners and flushing in-flight work.",
    ),
    CardSeed(
        concept_id="ops.slis_slos",
        card_type="feynman",
        bloom_level=2,
        prompt=(
            "Intern-simple Roman Hinglish mein SLI, SLO aur Error Budget ka relation samjhao. "
            "99.9% monthly SLO mein roughly kitna downtime allowed hai, aur 100% reliability target "
            "kyun counterproductive hoti hai?"
        ),
        hint_1="Indicator = measurement, Objective = target, Budget = kitni galti allow hai. 30 din mein 0.1% kitne minute hote hain?",
        hint_2="99.9% = ~43.2 min/month error budget; 100% target feature launches freeze kar deta hai aur cost exponentially badha deta hai.",
        expected_points=(
            "SLI = quantitative user-facing metric (e.g. % requests < 300ms & non-5xx)",
            "SLO = target threshold for SLI over a window (e.g. 99.9% over 30 days)",
            "Error Budget = 100% - SLO (~43 minutes/month for 99.9%); governs release speed vs reliability investment",
            "100% SLO is wrong target: infinite cost and zero room for experiments/deploys",
        ),
        memory_trick="SLI = Speedometer, SLO = Speed Limit, Error Budget = Mahine ke 43 minute ka buffer — khatam toh naye launches pause, reliability pe focus!",
        mental_model="Use error budgets to turn reliability vs feature velocity from an argument into a data-driven policy.",
    ),
    # 8. DSA & Security
    CardSeed(
        concept_id="dsa.sliding_window",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Longest substring without repeating characters ya subarray sum <= K mein nested loops O(N^2) "
            "kyun slow hain, aur Sliding Window kab O(N) kaam karta hai — aur kab FAIL hota hai "
            "(e.g. negative numbers)?"
        ),
        hint_1="Left pointer sirf right move karta hai — ye monotonicity kis condition pe depend karti hai?",
        hint_2="Jab window expand/shrink karne pe condition monotonic ho (e.g. non-negative numbers), tab dono pointers total 2N moves mein O(N) dete hain; negative numbers monotonicity tod dete hain (prefix sum + hashmap lagta hai).",
        expected_points=(
            "Two pointers (left, right) each traverse array at most once -> O(N) time instead of O(N^2)",
            "Requires monotonic window invariant (shrinking left restores validity)",
            "Fails for subarray sum with negative numbers because shrinking/expanding isn't monotonic (use prefix sum + hashmap)",
            "Maintain frequency map/set incrementally on enter/exit in O(1)",
        ),
        memory_trick="Sliding Window = Train ki khidki — aage badhao jab valid ho, peeche se sikodo jab rule toote; negative numbers mein monotonicity toot jaati hai!",
        mental_model="Reach for Sliding Window whenever a contiguous subarray/substring constraint is monotonic under expand/shrink.",
    ),
    CardSeed(
        concept_id="dsa.graphs_shortest_path",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "3 real systems problems: (1) Unweighted social hops, (2) Build/skill DAG execution order, "
            "(3) Weighted network routing (non-negative latencies). Har ek ke liye exact graph algorithm, "
            "time complexity, aur ek classic edge case (cycle / negative weight) batao."
        ),
        hint_1="Unweighted -> level-by-level queue; DAG order -> in-degree; Weighted non-negative -> min-heap.",
        hint_2="BFS O(V+E), Kahn Topo-Sort O(V+E) (detects cycles when output < V), Dijkstra O((V+E) log V) (breaks on negative edges -> Bellman-Ford).",
        expected_points=(
            "Unweighted shortest path -> BFS with visited-on-enqueue in O(V+E)",
            "DAG dependency resolution -> Topological Sort (Kahn's in-degree queue or DFS) in O(V+E); catches cycles",
            "Non-negative weighted shortest path -> Dijkstra with min-heap in O((V+E) log V)",
            "Edge cases: Dijkstra fails on negative edge weights (use Bellman-Ford); disconnected graphs need loop over all nodes",
        ),
        memory_trick="Barabar kadam = BFS, Pehle-baad (DAG) = Topo-Sort, Tol-mol (weights >= 0) = Dijkstra min-heap!",
        mental_model="Choose graph traversal by edge property (unweighted, DAG, non-negative weighted) and always guard against cycles.",
    ),
    CardSeed(
        concept_id="dsa.dp_state",
        card_type="feynman",
        bloom_level=3,
        prompt=(
            "Interview mein DP question dekhte hi blank hone se bachne ka 4-step framework kya hai? "
            "Top-down memoization vs bottom-up tabulation ka practical trade-off batao."
        ),
        hint_1="Code likhne se pehle sabse important cheez kya define karni hoti hai: loop ya `dp[state]` ka exact meaning?",
        hint_2="1) State meaning, 2) Recurrence/choices, 3) Base cases, 4) Memoize/Tabulate + space optimization.",
        expected_points=(
            "Step 1: Define exact meaning of dp(state) with minimal variables capturing future decisions",
            "Step 2: Write recurrence transition over choices + Step 3: Base cases",
            "Top-down memoization is intuitive and only computes reachable states (watch recursion depth)",
            "Bottom-up tabulation avoids stack overflow and enables O(1)/rolling-row space optimization",
        ),
        memory_trick="DP = 4S Formula: State -> Step (transition) -> Start (base case) -> Shrink (space optimize)!",
        mental_model="Every DP problem collapses once you define the minimal state needed to make the next decision independently.",
    ),
    CardSeed(
        concept_id="sec.authn_oauth_pkce",
        card_type="scenario",
        bloom_level=3,
        prompt=(
            "AuthN vs AuthZ mein farq batao, aur 2 real prod traps: (1) JWT mein 30-day expiry rakh ke "
            "logout/revocation kaise toot jaata hai? (2) Mobile/SPA OAuth app mein client_secret rakhne "
            "ke bajay PKCE kyun mandatory hai?"
        ),
        hint_1="Stateless JWT expire hone se pehle server ko bina DB/blocklist check ke invalidate nahi hota; aur SPA/mobile code public hota hai.",
        hint_2="Short-lived access JWT (5-15m) + rotating refresh token in HttpOnly cookie; PKCE code_verifier/code_challenge prevents auth-code interception without a client secret.",
        expected_points=(
            "AuthN = who are you (identity); AuthZ = what are you allowed to do (permissions/RBAC/ABAC)",
            "Long-lived stateless JWTs cannot be easily revoked on logout/compromise -> use short access TTL + revocable rotating refresh tokens",
            "Always verify JWT signature, pinned alg (block alg=none), exp, iss, and aud",
            "Public clients (SPA/mobile) cannot keep client_secret safe -> OAuth2 Authorization Code + PKCE stops code interception",
        ),
        memory_trick="AuthN = Airport ID Card, AuthZ = Boarding Pass Gate; JWT = Short pass (15m), PKCE = Dynamic secret handshake!",
        mental_model="Keep stateless tokens short-lived, enforce strict JWT claim/alg validation, and use Authorization Code + PKCE for public clients.",
    ),
    CardSeed(
        concept_id="sec.ssrf_injection",
        card_type="scenario",
        bloom_level=4,
        prompt=(
            "Tumhara backend user-provided webhook URL fetch karta hai (`requests.get(url)`). Attacker "
            "`http://169.254.169.254/latest/meta-data/` ya redirect bhej kar cloud IAM creds chura "
            "sakta hai! Ye kaunsa attack hai aur solid 5-YoE defense-in-depth fix kya hai?"
        ),
        hint_1="Sirf string check `'localhost' not in url` kyun fail ho jaata hai (DNS rebinding, IPv6, 302 redirect)?",
        hint_2="Ye SSRF hai. Fix: allowlist scheme (https), DNS resolve karke IP ko private/loopback/link-local ranges ke against block karo, redirects validate/disable karo, aur IMDSv2 + egress firewall lagao.",
        expected_points=(
            "Attack is SSRF (Server-Side Request Forgery) targeting cloud metadata / internal services",
            "String-only URL checks are bypassed via DNS rebinding, alternate IP encodings, IPv6, or HTTP 302 redirects",
            "Resolve DNS and block private/loopback/link-local/metadata IPs at connect time; disable or re-validate redirects",
            "Defense-in-depth: strict egress allowlist/proxy, IMDSv2, least-privilege IAM, plus parameterized queries for SQLi",
        ),
        memory_trick="SSRF = Guest ne waiter ko kitchen ke locker (169.254.169.254) se paise laane bhej diya — har redirect & resolved IP check karo!",
        mental_model="Never trust user-supplied URLs or SQL inputs: validate resolved IPs + redirects for SSRF and parameterize all SQL.",
    ),
)
