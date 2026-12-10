"""
Curated Gold TS / JS / React + SQL Code-Review Cases (12 Real Bugs + 12 Clean Diffs).

Used both to enrich SFT/GRPO with high-signal React & SQL edge cases and as a
rock-solid core slice of the before/after benchmark suite.
"""

from __future__ import annotations

from typing import List

GOLD_CASES: List[dict] = [
    # ---- 1. SQL Injection via template literal ----
    {
        "language": "TypeScript + SQL",
        "pr_title": "Add user lookup endpoint by email",
        "file": "src/api/users.ts",
        "diff": (
            "--- a/src/api/users.ts\n"
            "+++ b/src/api/users.ts\n"
            "@@ -12,4 +12,9 @@\n"
            "  12 | export async function findUserByEmail(db: Pool, email: string) {\n"
            "+ 13 |   const sql = `SELECT id, email, role FROM users WHERE email = '${email}'`;\n"
            "+ 14 |   const { rows } = await db.query(sql);\n"
            "+ 15 |   return rows[0] ?? null;\n"
            "  16 | }\n"
        ),
        "has_bug": True,
        "target_lines": [13, 14],
        "severity": "high",
        "category": "security",
        "title": "SQL injection via interpolated email parameter",
        "explanation": "Interpolating untrusted `email` directly into a SQL template literal allows SQL injection and full database compromise.",
        "suggestion": "Use a parameterized query: `await db.query('SELECT id, email, role FROM users WHERE email = $1', [email])`.",
        "keywords": ["sql", "injection", "parameterized", "email", "interpolated", "query"],
    },
    # ---- 2. SQL DELETE missing WHERE clause ----
    {
        "language": "SQL",
        "pr_title": "Purge expired sessions migration helper",
        "file": "db/cleanup_sessions.sql",
        "diff": (
            "--- a/db/cleanup_sessions.sql\n"
            "+++ b/db/cleanup_sessions.sql\n"
            "@@ -1,3 +1,6 @@\n"
            "+  1 | BEGIN;\n"
            "+  2 | DELETE FROM user_sessions;\n"
            "+  3 | -- expires_at < NOW() - INTERVAL '30 days'\n"
            "+  4 | COMMIT;\n"
        ),
        "has_bug": True,
        "target_lines": [2, 3],
        "severity": "high",
        "category": "sql",
        "title": "Unbounded DELETE wipes entire user_sessions table",
        "explanation": "The `WHERE` filter is commented out, so `DELETE FROM user_sessions;` deletes every active user session in the table.",
        "suggestion": "Restore the filter: `DELETE FROM user_sessions WHERE expires_at < NOW() - INTERVAL '30 days';`.",
        "keywords": ["delete", "where", "table", "all", "sessions", "expires_at", "unbounded"],
    },
    # ---- 3. SQL = NULL instead of IS NULL ----
    {
        "language": "SQL",
        "pr_title": "Query unassigned support tickets",
        "file": "sql/unassigned_tickets.sql",
        "diff": (
            "--- a/sql/unassigned_tickets.sql\n"
            "+++ b/sql/unassigned_tickets.sql\n"
            "@@ -1,2 +1,7 @@\n"
            "+  1 | SELECT id, subject, created_at\n"
            "+  2 | FROM support_tickets\n"
            "+  3 | WHERE status = 'open'\n"
            "+  4 |   AND assignee_id = NULL\n"
            "+  5 | ORDER BY created_at ASC;\n"
        ),
        "has_bug": True,
        "target_lines": [4],
        "severity": "high",
        "category": "sql",
        "title": "Comparison with `= NULL` always evaluates unknown",
        "explanation": "In SQL, `assignee_id = NULL` is never true (it evaluates to UNKNOWN), so this query will always return zero rows.",
        "suggestion": "Replace `assignee_id = NULL` with `assignee_id IS NULL`.",
        "keywords": ["null", "is", "assignee_id", "unknown", "empty", "rows"],
    },
    # ---- 4. SQL LEFT JOIN sabotaged by WHERE clause on right table ----
    {
        "language": "SQL",
        "pr_title": "List all customers and their 2026 orders",
        "file": "sql/customer_orders.sql",
        "diff": (
            "--- a/sql/customer_orders.sql\n"
            "+++ b/sql/customer_orders.sql\n"
            "@@ -1,2 +1,8 @@\n"
            "+  1 | SELECT c.id, c.name, COUNT(o.id) AS order_count\n"
            "+  2 | FROM customers c\n"
            "+  3 | LEFT JOIN orders o ON o.customer_id = c.id\n"
            "+  4 | WHERE o.created_at >= '2026-01-01'\n"
            "+  5 | GROUP BY c.id, c.name;\n"
        ),
        "has_bug": True,
        "target_lines": [3, 4],
        "severity": "medium",
        "category": "sql",
        "title": "WHERE filter on right table turns LEFT JOIN into INNER JOIN",
        "explanation": "Filtering `o.created_at >= '2026-01-01'` in `WHERE` discards rows where `o.created_at` is NULL, silently dropping customers with zero orders.",
        "suggestion": "Move `AND o.created_at >= '2026-01-01'` into the `LEFT JOIN ... ON` clause.",
        "keywords": ["left", "join", "inner", "where", "null", "customers", "clause"],
    },
    # ---- 5. React useEffect race condition (no AbortController / stale response) ----
    {
        "language": "TypeScript React",
        "pr_title": "Fetch search results as user types",
        "file": "src/components/SearchBox.tsx",
        "diff": (
            "--- a/src/components/SearchBox.tsx\n"
            "+++ b/src/components/SearchBox.tsx\n"
            "@@ -8,4 +8,14 @@\n"
            "   8 | export function SearchBox({ query }: { query: string }) {\n"
            "   9 |   const [items, setItems] = useState<string[]>([]);\n"
            "+ 10 |   useEffect(() => {\n"
            "+ 11 |     fetch(`/api/search?q=${encodeURIComponent(query)}`)\n"
            "+ 12 |       .then((r) => r.json())\n"
            "+ 13 |       .then((data) => setItems(data.results));\n"
            "+ 14 |   }, [query]);\n"
            "  15 |   return <ul>{items.map((x) => <li key={x}>{x}</li>)}</ul>;\n"
            "  16 | }\n"
        ),
        "has_bug": True,
        "target_lines": [10, 11, 13, 14],
        "severity": "medium",
        "category": "react",
        "title": "Out-of-order fetch race condition in useEffect",
        "explanation": "If `query` changes rapidly, an older slow fetch can resolve after a newer one and overwrite `items` with stale results.",
        "suggestion": "Create an `AbortController` (or `let cancelled = false`) inside `useEffect`, pass `signal`, and abort in the cleanup function.",
        "keywords": ["race", "abortcontroller", "cleanup", "stale", "useeffect", "fetch", "cancelled"],
    },
    # ---- 6. React direct state array mutation ----
    {
        "language": "TypeScript React",
        "pr_title": "Add item to todo list",
        "file": "src/components/TodoList.tsx",
        "diff": (
            "--- a/src/components/TodoList.tsx\n"
            "+++ b/src/components/TodoList.tsx\n"
            "@@ -5,4 +5,10 @@\n"
            "   5 | export function TodoList() {\n"
            "   6 |   const [todos, setTodos] = useState<string[]>([]);\n"
            "+  7 |   function addTodo(text: string) {\n"
            "+  8 |     todos.push(text);\n"
            "+  9 |     setTodos(todos);\n"
            "+ 10 |   }\n"
            "  11 |   return <button onClick={() => addTodo('New')}>Add</button>;\n"
            "  12 | }\n"
        ),
        "has_bug": True,
        "target_lines": [8, 9],
        "severity": "high",
        "category": "react",
        "title": "Direct state mutation prevents React re-render",
        "explanation": "Calling `todos.push(text)` mutates the existing array in place; `setTodos(todos)` passes the same reference so React bails out of re-rendering.",
        "suggestion": "Use a functional immutable update: `setTodos((prev) => [...prev, text])`.",
        "keywords": ["mutate", "mutation", "push", "reference", "rerender", "immutable", "state"],
    },
    # ---- 7. React XSS via dangerouslySetInnerHTML ----
    {
        "language": "TypeScript React",
        "pr_title": "Render user bio preview",
        "file": "src/components/ProfileBio.tsx",
        "diff": (
            "--- a/src/components/ProfileBio.tsx\n"
            "+++ b/src/components/ProfileBio.tsx\n"
            "@@ -1,3 +1,8 @@\n"
            "+  1 | export function ProfileBio({ bioHtml }: { bioHtml: string }) {\n"
            "+  2 |   return (\n"
            "+  3 |     <div\n"
            "+  4 |       className=\"bio\"\n"
            "+  5 |       dangerouslySetInnerHTML={{ __html: bioHtml }}\n"
            "+  6 |     />\n"
            "+  7 |   );\n"
            "+  8 | }\n"
        ),
        "has_bug": True,
        "target_lines": [5],
        "severity": "high",
        "category": "security",
        "title": "Stored XSS via unsanitized dangerouslySetInnerHTML",
        "explanation": "Rendering raw `bioHtml` with `dangerouslySetInnerHTML` allows arbitrary script execution in viewers' browsers if user-controlled.",
        "suggestion": "Sanitize `bioHtml` with DOMPurify (`DOMPurify.sanitize(bioHtml)`) or render plain text / safe markdown.",
        "keywords": ["xss", "sanitize", "dompurify", "dangerouslysetinnerhtml", "script", "untrusted"],
    },
    # ---- 8. JS forEach(async ...) does not await ----
    {
        "language": "TypeScript",
        "pr_title": "Send notifications to all recipients before returning",
        "file": "src/services/notify.ts",
        "diff": (
            "--- a/src/services/notify.ts\n"
            "+++ b/src/services/notify.ts\n"
            "@@ -4,3 +4,9 @@\n"
            "   4 | export async function notifyAll(userIds: string[]) {\n"
            "+  5 |   userIds.forEach(async (id) => {\n"
            "+  6 |     await sendEmail(id);\n"
            "+  7 |   });\n"
            "+  8 |   return { sent: userIds.length };\n"
            "   9 | }\n"
        ),
        "has_bug": True,
        "target_lines": [5, 6],
        "severity": "high",
        "category": "bug",
        "title": "Array.forEach ignores async promises and returns early",
        "explanation": "`forEach` does not await async callbacks, so `notifyAll` resolves immediately before emails are sent and any rejections become unhandled.",
        "suggestion": "Use `await Promise.all(userIds.map((id) => sendEmail(id)))` or a `for (const id of userIds)` loop.",
        "keywords": ["foreach", "async", "await", "promise", "unhandled", "early"],
    },
    # ---- 9. JS Array.sort() numeric lexicographical bug + in-place mutation ----
    {
        "language": "TypeScript",
        "pr_title": "Return lowest prices first",
        "file": "src/utils/pricing.ts",
        "diff": (
            "--- a/src/utils/pricing.ts\n"
            "+++ b/src/utils/pricing.ts\n"
            "@@ -1,2 +1,5 @@\n"
            "+  1 | export function getLowestPrices(prices: number[], limit: number): number[] {\n"
            "+  2 |   return prices.sort().slice(0, limit);\n"
            "+  3 | }\n"
        ),
        "has_bug": True,
        "target_lines": [2],
        "severity": "high",
        "category": "bug",
        "title": "Array.sort() sorts numbers as strings and mutates input",
        "explanation": "Calling `prices.sort()` without a comparator sorts lexicographically (`[100, 20]` stays `[100, 20]`) and mutates the caller's array in place.",
        "suggestion": "Copy and pass a numeric comparator: `[...prices].sort((a, b) => a - b).slice(0, limit)`.",
        "keywords": ["sort", "comparator", "string", "lexicographical", "mutates", "numeric"],
    },
    # ---- 10. TypeScript falsy zero trap ----
    {
        "language": "TypeScript",
        "pr_title": "Apply optional discount percentage",
        "file": "src/utils/discount.ts",
        "diff": (
            "--- a/src/utils/discount.ts\n"
            "+++ b/src/utils/discount.ts\n"
            "@@ -1,2 +1,6 @@\n"
            "+  1 | export function effectiveDiscount(customPct?: number, defaultPct = 10): number {\n"
            "+  2 |   return customPct || defaultPct;\n"
            "+  3 | }\n"
        ),
        "has_bug": True,
        "target_lines": [2],
        "severity": "medium",
        "category": "typescript",
        "title": "Logical OR falls back to default when customPct is 0",
        "explanation": "`0` is falsy in JavaScript, so passing `customPct = 0` (explicitly 0% discount) wrongly returns `defaultPct` (10%).",
        "suggestion": "Use nullish coalescing: `return customPct ?? defaultPct;`.",
        "keywords": ["falsy", "zero", "nullish", "coalescing", "custompct", "default"],
    },
    # ---- 11. React memory leak: window event listener never removed ----
    {
        "language": "TypeScript React",
        "pr_title": "Track window width for responsive layout",
        "file": "src/hooks/useWindowWidth.ts",
        "diff": (
            "--- a/src/hooks/useWindowWidth.ts\n"
            "+++ b/src/hooks/useWindowWidth.ts\n"
            "@@ -1,3 +1,11 @@\n"
            "+  1 | export function useWindowWidth() {\n"
            "+  2 |   const [width, setWidth] = useState(window.innerWidth);\n"
            "+  3 |   useEffect(() => {\n"
            "+  4 |     window.addEventListener('resize', () => setWidth(window.innerWidth));\n"
            "+  5 |   }, []);\n"
            "+  6 |   return width;\n"
            "+  7 | }\n"
        ),
        "has_bug": True,
        "target_lines": [3, 4, 5],
        "severity": "medium",
        "category": "react",
        "title": "Missing cleanup leaks window resize listener on unmount",
        "explanation": "An anonymous resize listener is attached without returning a cleanup function, leaking listeners every time the component mounts/unmounts.",
        "suggestion": "Define `const onResize = () => setWidth(window.innerWidth);`, attach it, and return `() => window.removeEventListener('resize', onResize)`.",
        "keywords": ["cleanup", "leak", "removeeventlistener", "unmount", "resize", "listener"],
    },
    # ---- 12. TypeScript unsafe non-null / type assertion on JSON.parse ----
    {
        "language": "TypeScript",
        "pr_title": "Read cached user session from localStorage",
        "file": "src/auth/session.ts",
        "diff": (
            "--- a/src/auth/session.ts\n"
            "+++ b/src/auth/session.ts\n"
            "@@ -1,3 +1,8 @@\n"
            "+  1 | export function loadSession(): { token: string; userId: string } | null {\n"
            "+  2 |   const raw = localStorage.getItem('session');\n"
            "+  3 |   if (!raw) return null;\n"
            "+  4 |   return JSON.parse(raw) as { token: string; userId: string };\n"
            "+  5 | }\n"
        ),
        "has_bug": True,
        "target_lines": [4],
        "severity": "medium",
        "category": "typescript",
        "title": "Unhandled JSON.parse throws and unsafe cast skips validation",
        "explanation": "Corrupted `localStorage` data causes `JSON.parse` to throw an uncaught `SyntaxError`, and `as` bypasses runtime validation of `token`/`userId`.",
        "suggestion": "Wrap `JSON.parse` in `try/catch` returning `null` on failure and validate that `token` and `userId` are strings.",
        "keywords": ["json", "parse", "try", "catch", "throw", "validate", "corrupted"],
    },
    # =========================================================================
    # 12 CLEAN PRODUCTION DIFFS (Ground truth: LGTM — zero false-positive spam!)
    # =========================================================================
    {
        "language": "TypeScript + SQL",
        "pr_title": "Parameterized user lookup by email",
        "file": "src/api/users.ts",
        "diff": (
            "--- a/src/api/users.ts\n"
            "+++ b/src/api/users.ts\n"
            "@@ -12,4 +12,8 @@\n"
            "  12 | export async function findUserByEmail(db: Pool, email: string) {\n"
            "+ 13 |   const { rows } = await db.query(\n"
            "+ 14 |     'SELECT id, email, role FROM users WHERE email = $1 LIMIT 1',\n"
            "+ 15 |     [email.trim().toLowerCase()]\n"
            "+ 16 |   );\n"
            "+ 17 |   return rows[0] ?? null;\n"
            "  18 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "SQL",
        "pr_title": "Purge sessions older than 30 days",
        "file": "db/cleanup_sessions.sql",
        "diff": (
            "--- a/db/cleanup_sessions.sql\n"
            "+++ b/db/cleanup_sessions.sql\n"
            "@@ -1,2 +1,5 @@\n"
            "+  1 | DELETE FROM user_sessions\n"
            "+  2 | WHERE expires_at < NOW() - INTERVAL '30 days';\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "SQL",
        "pr_title": "List all customers and count their 2026 orders",
        "file": "sql/customer_orders.sql",
        "diff": (
            "--- a/sql/customer_orders.sql\n"
            "+++ b/sql/customer_orders.sql\n"
            "@@ -1,2 +1,7 @@\n"
            "+  1 | SELECT c.id, c.name, COUNT(o.id) AS order_count\n"
            "+  2 | FROM customers c\n"
            "+  3 | LEFT JOIN orders o\n"
            "+  4 |   ON o.customer_id = c.id AND o.created_at >= '2026-01-01'\n"
            "+  5 | GROUP BY c.id, c.name;\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "SQL",
        "pr_title": "Query open unassigned tickets",
        "file": "sql/unassigned_tickets.sql",
        "diff": (
            "--- a/sql/unassigned_tickets.sql\n"
            "+++ b/sql/unassigned_tickets.sql\n"
            "@@ -1,2 +1,6 @@\n"
            "+  1 | SELECT id, subject, created_at\n"
            "+  2 | FROM support_tickets\n"
            "+  3 | WHERE status = 'open' AND assignee_id IS NULL\n"
            "+  4 | ORDER BY created_at ASC\n"
            "+  5 | LIMIT 100;\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript React",
        "pr_title": "Cancel stale search requests on query change",
        "file": "src/components/SearchBox.tsx",
        "diff": (
            "--- a/src/components/SearchBox.tsx\n"
            "+++ b/src/components/SearchBox.tsx\n"
            "@@ -8,4 +8,18 @@\n"
            "   8 | export function SearchBox({ query }: { query: string }) {\n"
            "   9 |   const [items, setItems] = useState<string[]>([]);\n"
            "+ 10 |   useEffect(() => {\n"
            "+ 11 |     const ctrl = new AbortController();\n"
            "+ 12 |     fetch(`/api/search?q=${encodeURIComponent(query)}`, { signal: ctrl.signal })\n"
            "+ 13 |       .then((r) => (r.ok ? r.json() : Promise.reject(new Error('Request failed'))))\n"
            "+ 14 |       .then((data) => setItems(Array.isArray(data.results) ? data.results : []))\n"
            "+ 15 |       .catch((err) => { if (err.name !== 'AbortError') setItems([]); });\n"
            "+ 16 |     return () => ctrl.abort();\n"
            "+ 17 |   }, [query]);\n"
            "  18 |   return <ul>{items.map((x) => <li key={x}>{x}</li>)}</ul>;\n"
            "  19 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript React",
        "pr_title": "Immutable todo list addition",
        "file": "src/components/TodoList.tsx",
        "diff": (
            "--- a/src/components/TodoList.tsx\n"
            "+++ b/src/components/TodoList.tsx\n"
            "@@ -5,4 +5,9 @@\n"
            "   5 | export function TodoList() {\n"
            "   6 |   const [todos, setTodos] = useState<string[]>([]);\n"
            "+  7 |   function addTodo(text: string) {\n"
            "+  8 |     setTodos((prev) => [...prev, text]);\n"
            "+  9 |   }\n"
            "  10 |   return <button onClick={() => addTodo('New')}>Add</button>;\n"
            "  11 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript",
        "pr_title": "Await all notification emails cleanly",
        "file": "src/services/notify.ts",
        "diff": (
            "--- a/src/services/notify.ts\n"
            "+++ b/src/services/notify.ts\n"
            "@@ -4,3 +4,7 @@\n"
            "   4 | export async function notifyAll(userIds: string[]) {\n"
            "+  5 |   await Promise.all(userIds.map((id) => sendEmail(id)));\n"
            "+  6 |   return { sent: userIds.length };\n"
            "   7 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript",
        "pr_title": "Sort prices numerically without mutating caller array",
        "file": "src/utils/pricing.ts",
        "diff": (
            "--- a/src/utils/pricing.ts\n"
            "+++ b/src/utils/pricing.ts\n"
            "@@ -1,2 +1,5 @@\n"
            "+  1 | export function getLowestPrices(prices: readonly number[], limit: number): number[] {\n"
            "+  2 |   return [...prices].sort((a, b) => a - b).slice(0, Math.max(0, limit));\n"
            "+  3 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript",
        "pr_title": "Use nullish coalescing for optional discount",
        "file": "src/utils/discount.ts",
        "diff": (
            "--- a/src/utils/discount.ts\n"
            "+++ b/src/utils/discount.ts\n"
            "@@ -1,2 +1,5 @@\n"
            "+  1 | export function effectiveDiscount(customPct?: number, defaultPct = 10): number {\n"
            "+  2 |   return customPct ?? defaultPct;\n"
            "+  3 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript React",
        "pr_title": "Clean up window resize listener on unmount",
        "file": "src/hooks/useWindowWidth.ts",
        "diff": (
            "--- a/src/hooks/useWindowWidth.ts\n"
            "+++ b/src/hooks/useWindowWidth.ts\n"
            "@@ -1,3 +1,11 @@\n"
            "+  1 | export function useWindowWidth() {\n"
            "+  2 |   const [width, setWidth] = useState(() => (typeof window !== 'undefined' ? window.innerWidth : 0));\n"
            "+  3 |   useEffect(() => {\n"
            "+  4 |     const onResize = () => setWidth(window.innerWidth);\n"
            "+  5 |     window.addEventListener('resize', onResize);\n"
            "+  6 |     return () => window.removeEventListener('resize', onResize);\n"
            "+  7 |   }, []);\n"
            "+  8 |   return width;\n"
            "+  9 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "TypeScript",
        "pr_title": "Safely parse and validate stored session",
        "file": "src/auth/session.ts",
        "diff": (
            "--- a/src/auth/session.ts\n"
            "+++ b/src/auth/session.ts\n"
            "@@ -1,3 +1,13 @@\n"
            "+  1 | export function loadSession(): { token: string; userId: string } | null {\n"
            "+  2 |   const raw = localStorage.getItem('session');\n"
            "+  3 |   if (!raw) return null;\n"
            "+  4 |   try {\n"
            "+  5 |     const parsed: unknown = JSON.parse(raw);\n"
            "+  6 |     if (parsed && typeof parsed === 'object' && 'token' in parsed && 'userId' in parsed) {\n"
            "+  7 |       const { token, userId } = parsed as Record<string, unknown>;\n"
            "+  8 |       if (typeof token === 'string' && typeof userId === 'string') return { token, userId };\n"
            "+  9 |     }\n"
            "+ 10 |   } catch {\n"
            "+ 11 |     return null;\n"
            "+ 12 |   }\n"
            "+ 13 |   return null;\n"
            "+ 14 | }\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
    {
        "language": "SQL",
        "pr_title": "Add composite index for tenant order lookup",
        "file": "db/migrations/2026_add_orders_idx.sql",
        "diff": (
            "--- a/db/migrations/2026_add_orders_idx.sql\n"
            "+++ b/db/migrations/2026_add_orders_idx.sql\n"
            "@@ -1,2 +1,4 @@\n"
            "+  1 | CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_orders_tenant_created\n"
            "+  2 |   ON orders (tenant_id, created_at DESC);\n"
        ),
        "has_bug": False,
        "target_lines": [],
        "keywords": [],
    },
]
