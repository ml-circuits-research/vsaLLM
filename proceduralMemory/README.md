# Learned procedure inventory

There are no installed solutions here. Run `node proceduralMemory/inventory.mjs runs/<dialogue> runs/<evaluation>.json` to list the linked procedure identifiers, training support and actual use. Omit the report to list the library without usage data. Reads occur offline. The model never opens this report.

Each training run saves the exact procedure bodies in `library` inside the specialist's compressed archive under the ignored `runs/` folder. A conversation fit pins each specialist's hash. The three induction modules build arithmetic trees, typed implications and collection expressions from training data. An identifier alone is insufficient for reuse. A change to a primitive's meaning needs a new build even if the old identifier is unchanged.

A successful arithmetic subcall counts even if a later subcall fails. A derived claim counts when it is produced. A collection result counts when returned, including a negative observation. An unused procedure is evidence to investigate visibility and selection, never a reason to silently delete a method. Display counts separately from task accuracy. Multiple minimum-cost variants can implement the same behavior.
