"""Human reference and fidelity measures for the JISA extension.

The annotation pipeline lives in ``annotator``.  This package holds everything
that compares its output with the people who rated the same PerceptSent images:

``data``        ratings as a long table, one row per rating
``groups``      BR and non-BR annotator groups
``image_sets``  the fidelity set and the nested persona-profile sets
``stats``       normalised earth mover's distance, bootstraps, corrections
``tags``        the perception tag map (raw label -> category -> form option)
``human_groups``  how the two annotator groups differ (plan section 3.4)
``per_image``   per-image persona contrasts and variance components (3.3)
``perceptions`` perception fidelity against the annotators' own tags (3.5)
``fidelity``    closeness and difference of personas against real groups (3.5)

References
----------
The persona design and the 50-image corpus come from the workshop paper
(da Silva, Minetto, Silver, Silva, IEEE DCOSS-UrbCom 2026, arXiv:2604.28048).
The comparison of perception tags across personas is PANDORA
(da Silva, Ratto, Delgado, Minetto, Silver, Silva, EMNLP 2026 PANDORA workshop,
arXiv:2605.29064).  Closeness and difference are the accuracy and adaptability
terms of Population Fidelity (da Silva, Lukk, Sutani, Moturu, Yang, Silver,
Ratto, Silva, arXiv:2609.36253).  BibTeX entries are in ``docs/references.bib``.
"""
