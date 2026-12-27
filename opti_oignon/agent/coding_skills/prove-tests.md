# prove-tests

## When to Use
The tests pass, and you must know whether they would notice a mistake.

## Procedure
1. Copy the files you will touch to /tmp, to compare at the end. Run the tests as they are: green. Note the number.
2. Pick the lines that matter most: a condition, a limit, a returned value, a line that deletes or refuses.
3. Change one of them so that the code is wrong: turn < into <=, return early, drop the check. Only one.
4. Run the tests. Red: put the line back and go to the next. Green: nothing guards this line.
5. For each unguarded line, write a test that fails with the wrong code and passes with the right one.
6. Put everything back.

## Pitfalls
- A test that fails for a broken import or a typo proves nothing: read why it is red.
- Never leave a wrong line behind: compare with the start before you finish.

## Verification
The code is as it was, the tests are green. Say which lines are guarded and which are not.
