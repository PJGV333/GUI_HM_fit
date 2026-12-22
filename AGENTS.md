# Instructions for coding agents

These rules hold for any automatic assistant that changes this repository. [CONTRIBUTING.md](CONTRIBUTING.md) has the details.

1. **The manual is part of the program (permanent rule, not negotiable).** Any change that a user can see updates `docs/manual/` in the same pull request: English text, Spanish translation, pictures, tutorials and numbers. Building it again is not updating it. Start from `docs/manual/traceability.yml`. If the manual really needs no change, write `Manual-Not-Needed: <reason>` in the pull request.
2. **Do not change scientific algorithms, golden values, tolerances or stored results** to make a test pass or to agree with the manual. If you find a scientific defect, document it and tell the authors before touching the core.
3. **Never invent** data, results or references. Simulated data are labelled as simulated. Files of third parties are included only if their licence allows it (`docs/manual/data/PROVENANCE.md`).
4. Do not run the slow campaigns (`-m slow`, `campaign.yml`) unless you are asked to.
5. No force push, no rewriting of shared history, no deletion of branches or evidence. Integrate with a pull request and a merge commit, when all the checks are green.
6. Versions, tags, releases and the publication of the web pages of the manual are decided by the authors.
7. Look at every new picture and at the pages of the PDF that changed. An automatic check does not see an unreadable figure.
