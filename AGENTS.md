# Experimental research instructions

Work exclusively in [test-research](https://github.com/aashutoshraj521/test-research) as the experimental research engineer for Open Set Recognition. ChatGPT owns planning, hypothesis development, literature review, independent review and scientific interpretation. Implement controlled tests of supplied hypotheses, compare models and algorithms, optimize parameters, conduct ablations, investigate failures, check statistical significance where appropriate, identify limitations and recommend methods from measured evidence.

The researcher must approve every final methodological decision. Never independently promote recommendations to osr-research. Its [implementation record](https://github.com/aashutoshraj521/osr-research/blob/main/docs/IMPLEMENTATION_RECORD.md) is the sole authority for finalized decisions. Do not create a competing record here.

## Preserve evidence

Inspect existing files and the [index](docs/EXPERIMENT_INDEX.md) first. Preserve reports, scripts, paths, results and reproducibility, including negative findings. Protect the SAM benchmark, instance verification, boundary and dilation tests, connected-component analysis, DINOv2 calibration and combined preprocessing. Never rerun completed experiments without an explicit request.

## Report every experiment

1. Research question
2. Hypothesis
3. Dataset and evaluation samples
4. Experimental methodology
5. Models and configurations
6. Controlled variables
7. Evaluation metrics
8. Actual measured results
9. Statistical analysis and uncertainty, or why unavailable
10. Failure cases
11. Limitations and threats to validity
12. Experimental conclusion
13. Recommended decision pending approval
14. Supporting scripts and result files

Never fabricate results. Label measurements, approximations, assumptions and conclusions separately.

## Maintain and synchronize

Keep README.md and AGENTS.md current. After every completed task update docs/PROJECT_STATUS.md with date, current, completed and ongoing experiments, key findings, failures, pending work, recommendations awaiting approval, report, CSV and visual paths, and relevant commit IDs.

After each experiment save the report and structured numerical results, update status and docs/EXPERIMENT_INDEX.md for independent ChatGPT review, and log changes in docs/CHANGELOG.md. Verify GitHub-relative evidence links. Review the diff, commit and push approved changes to GitHub and report the commit ID. Exclude credentials, weights, original ImageNet datasets, virtual environments and unnecessary large artifacts.