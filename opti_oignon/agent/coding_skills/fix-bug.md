# fix-bug

## When to Use
Something gives a wrong answer, fails or hangs.

## Procedure
1. Make it happen: write the smallest command or test that shows the wrong result. Run it and read the whole message.
2. If it does not happen, stop and say so. Do not fix what you could not see.
3. Turn it into a test in the project's test folder. Run it: it must fail with that same wrong result.
4. Find the cause before you change anything. Follow the wrong value back to where it is first wrong; print it if needed. State the cause in one sentence.
5. Look for every place that has the same cause, with grep.
6. Change the cause, not the place where it shows. Run the test: green.
7. Put the old line back for a moment and run the test: it must be red again. Then restore the fix.

## Pitfalls
- Catching the error, or adding a special case for the example, hides the bug.
- Two failed fixes mean the cause is not the one you think: go back to step 4 with a new observation.

## Verification
Run the whole test suite. Remove the prints. Say what the cause was, and where else it could have shown.
