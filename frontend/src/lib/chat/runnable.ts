/**
 * Which blocks of code can be run here, which language code is written in,
 * and what a run says of itself.
 *
 * Pure and dependency-free: it runs under Node as it is.
 */

const NAMES: Record<string, string> = {
	python: 'python', python3: 'python', py: 'python',
	r: 'r', rscript: 'r',
	bash: 'bash', sh: 'bash', shell: 'bash',
	javascript: 'javascript', js: 'javascript', mjs: 'javascript', node: 'javascript',
	perl: 'perl', pl: 'perl', ruby: 'ruby', rb: 'ruby', php: 'php',
	c: 'c', cpp: 'cpp', 'c++': 'cpp', cc: 'cpp', cxx: 'cpp',
	java: 'java', rust: 'rust', rs: 'rust'
};

/** How each language is written, in the order the choice shows them. */
export const SAID: Record<string, string> = {
	python: 'Python', r: 'R', bash: 'Bash', javascript: 'JavaScript', c: 'C', cpp: 'C++',
	java: 'Java', rust: 'Rust', php: 'PHP', ruby: 'Ruby', perl: 'Perl'
};

/** The choice that reads the language from the code itself. */
export const DETECT = 'auto';

/** The language a block is run as, or null when none here runs it. */
export function runsAs(label: string | null | undefined): string | null {
	const name = (label ?? '').trim().toLowerCase();
	return Object.hasOwn(NAMES, name) ? NAMES[name] : null;
}

/** What only one language writes: found first, it is the answer. */
const CERTAIN: [RegExp, string][] = [
	[/^#!.*\bpython/, 'python'], [/^#!.*\bRscript/, 'r'], [/^#!.*\bnode/, 'javascript'], [/^#!.*\bperl/, 'perl'],
	[/^#!.*\bruby/, 'ruby'], [/^#!.*\bphp/, 'php'], [/^#!.*\b(?:ba|z|da)?sh\b/, 'bash'], [/^\s{0,40}<\?php/, 'php'],
	[/\bpublic static void main\b/, 'java'], [/^[ \t]{0,40}(?:pub )?fn main\s?\(/m, 'rust']
];

/** What each language is known by, and how much each sign says. Every one is read on one line, from a fixed start. */
const SIGNS: Record<string, [RegExp, number][]> = {
	python: [[/^[ \t]*(?:async )?def \w+\(.*:/m, 4], [/^[ \t]*(?:from [\w.]+ )?import [\w.]+(?: as \w+|,|$| \w)/m, 2], [/^[ \t]*(?:if|for|while|elif|else|try|with|class)\b[^{;]*:[ \t]*(?:#.*)?$/m, 3], [/ for \w+ in [\w(]/, 2], [/\bprint\(/, 1], [/\bf["']/, 1], [/\bself\.|\bNone\b|\bTrue\b|\bFalse\b/, 1]],
	r: [[/<- ?function\(/, 4], [/^[ \t]*[\w.]+ ?<- ?/m, 3], [/\blibrary\(\w+\)/, 4], [/%>%|\|>/, 3], [/\bc\(/, 1], [/\bdata\.frame\(|\bggplot\(|\baes\(|\bread\.csv\(/, 3], [/\bTRUE\b|\bFALSE\b/, 1]],
	bash: [[/^[ \t]*(?:sudo|apt|cd|ls|mkdir|chmod|grep|sed|awk|cat|curl|wget|git|pip|npm|export|echo) /m, 2], [/^[ \t]*(?:if|while) \[/m, 4], [/^[ \t]*(?:fi|done|esac)\b/m, 4], [/\$\{?\w+\}?/, 1], [/;[ \t]*(?:then|do)\b/, 4]],
	javascript: [[/\bconsole\.log\(/, 4], [/^[ \t]*(?:const|let|var) [\w{[]/m, 3], [/=>/, 1], [/\brequire\(['"]/, 3], [/^[ \t]*(?:export |import ).* from ['"]/m, 4], [/\bfunction ?\w*\(/, 1], [/===/, 2], [/\bdocument\.|\bwindow\./, 2]],
	c: [[/^[ \t]*#[ \t]*include ?</m, 4], [/\bprintf\(/, 2], [/\bint main\(/, 3], [/\bmalloc\(|\bfree\(/, 2]],
	cpp: [[/^[ \t]*#[ \t]*include ?</m, 3], [/\bstd::/, 5], [/\bcout ?<</, 5], [/\busing namespace\b/, 5], [/\bint main\(/, 3], [/\btemplate ?</, 3], [/^[ \t]*#[ \t]*include ?<(?:iostream|vector|string|map|algorithm)>/m, 4]],
	java: [[/\bSystem\.out\.print/, 5], [/^[ \t]*import java[\w.]*;/m, 5], [/^[ \t]*(?:public|private|protected) (?:static |final |abstract )*(?:class|void|int|String)\b/m, 3]],
	rust: [[/\bprintln!\(/, 5], [/^[ \t]*let mut /m, 4], [/^[ \t]*use (?:std|crate)::/m, 5], [/^[ \t]*(?:pub )?(?:fn|impl|struct|enum) \w+/m, 2], [/->/, 1]],
	php: [[/^[ \t]*\$\w+ ?= ?/m, 2], [/\becho ['"$]/, 1], [/\$this->/, 3]],
	ruby: [[/^[ \t]*(?:puts|require ['"]|attr_\w+ :)/m, 3], [/^[ \t]*def \w+[^:]*$/m, 2], [/^[ \t]*end$/m, 2], [/ do \|\w+/, 4], [/\.each\b/, 1]],
	perl: [[/^[ \t]*use (?:strict|warnings)\b/m, 5], [/^[ \t]*my [$@%(]/m, 5], [/=~/, 2], [/\bprint ["$]/, 1]]
};

/** The language ``code`` is written in, or null when nothing says it, or two say it as much. */
export function writtenIn(code: string): string | null {
	const read = code.slice(0, 20_000).trimStart();
	for (const [sign, language] of CERTAIN) if (sign.test(read)) return language;
	const said = Object.entries(SIGNS)
		.map(([language, signs]) => ({ language, weight: signs.reduce((sum, [sign, weight]) => sum + (sign.test(read) ? weight : 0), 0) }))
		.sort((a, b) => b.weight - a.weight);
	return said[0].weight >= 2 && said[0].weight > said[1].weight ? said[0].language : null;
}

/** How long a run took, from the server's seconds. */
export function took(seconds: number): string {
	return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(1)} s`;
}
