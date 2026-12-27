# review

## When to Use
A change is ready and must be judged before it is kept: yours, or someone else's.

## Procedure
1. Read what was asked, then the whole change, file by file. Without git, copy the files to /tmp first, to compare at the end. Note each point asked that the change does not do.
2. For each changed function, try to break it: empty, one, many, wrong type, a missing file, twice in a row. Run it; do not guess.
3. Find who calls what changed, with grep, and check that each caller still gets what it expects.
4. For each new test, undo the line it is there for and run it. A test that stays green proves nothing. Put the line back each time, and run the test again.
5. Look for what should not be there: prints, dead code, a weakened test, a secret, a file nobody asked for.

## Pitfalls
- "It looks right" is no finding. Give the input, what came out, and what should have.
- Say how sure you are, and do not fill the list with matters of taste.

## Verification
Give the findings, worst first, each with the command that shows it. Then say what you did not look at.
