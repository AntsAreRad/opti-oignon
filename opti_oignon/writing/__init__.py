"""Long writing: a plan as a tree, a text written one leaf at a time, each sentence tied to its source.

``plan`` holds the document and the operations that change it, ``support`` ties a sentence to the complete source
sentence that justifies it and says when that sentence is no longer in its file, ``leaf`` writes one section with a
model it is handed. Nothing here opens a store, a file or a connection."""
