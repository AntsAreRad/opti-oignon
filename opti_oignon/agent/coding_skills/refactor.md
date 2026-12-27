# refactor

## When to Use
The code must be arranged better, and do exactly what it did.

## Procedure
1. Run the whole test suite before you touch anything. It must be green; note how many tests ran.
2. If what you will move has no test, write one that holds what it does today, odd cases included.
3. Find every use of what you will move, with grep: calls, imports, names in strings, documents.
4. Make one move: rename, extract, or displace. Not two together.
5. Run the tests. Green: go on. Red: undo this move, and make a smaller one.
6. Remove what is no longer used, once grep finds nothing that names it.

## Pitfalls
- A refactoring that also fixes something cannot be checked: do the fix apart, before or after.
- A test may follow a new name or import. If what it expects must change, what the code does has changed.

## Verification
The same number of tests ran as in step 1, or more, all green. Say what moved and what stayed.
