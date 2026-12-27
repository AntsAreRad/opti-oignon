# large-project

## When to Use
A program to write from a description, or work that needs many files.

## Procedure
1. Read the whole description. Write plan.txt: the parts, in the order they depend on each other, and for each the command that will show it works. Ten lines, not more.
2. Do not design everything first. Settle the first part only; the next ones will be clearer once it runs.
3. Make the shortest path that runs from one end to the other, even if it does almost nothing. Run it.
4. For each part: write its test, see it fail, write its file, see it pass. One file a reply, under 200 lines. When few rounds are left, finish the part under way and stop there.
5. After each part run every earlier test, then tick it in plan.txt with what you learned.
6. When the context has been shortened, read plan.txt and the list of files before you go on.

## Pitfalls
- A long thought about the whole work writes nothing. A small file that runs teaches more.
- Never leave a part red to start another one.
- A file that grows past 300 lines holds two things: split it.

## Verification
Run the examples the description gives, word for word. Remove plan.txt once every part is done. Say which parts are done, which are not, and what was not tried.
