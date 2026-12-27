# new-feature

## When to Use
The project works and must do something it does not do yet.

## Procedure
1. Say in one sentence what will be true afterwards. List the cases: the usual one, the empty one, the wrong input.
2. Find where it belongs: read the nearest code that does something alike, and its tests. Follow their shape and names.
3. Write one test for the usual case, in the project's own test folder. Run it. It must fail, and for the reason you expect: the thing is missing, not a wrong import.
4. Write the least code that makes this test pass. Run it, then the tests of that folder.
5. Take the next case of the list: test, red, code, green. One case at a time.
6. Break your code on purpose in one place, run the test, see it fail, put the code back.

## Pitfalls
- A test written after the code often tests what the code does, not what was asked.
- Do not change an existing test to make it pass. If it is wrong, say so and leave it.
- No option, layer or helper that no case of the list needs.

## Verification
Run the whole test suite. Say which cases of the list have a test, and which have none.
