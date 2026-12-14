# Literature review

Trigger for literature review requests or a search/verification task. Load before calling run_skill.

The executable handler audits the current selected paper list. It returns source identifiers, DOI verification status, missing metadata and any omitted entries. Unselected candidates never become research results through this skill. It performs no hidden HTTP request and does not select papers on the user's behalf.

Use the returned metadata to explain the selected corpus and its gaps. Metadata does not establish scientific findings. For claims about methods or experiments, obtain PDF excerpts and retain their source locations. Do not invent paper names, DOIs, pages or findings to fill a gap.
