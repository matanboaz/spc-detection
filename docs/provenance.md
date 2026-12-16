# Code and data provenance

This package grew out of work on the SPC research project. It is a new implementation of two specified-alternative Gaussian models. It is not a distribution of the historical research repository.

| Component | Origin and scope |
| --- | --- |
| Mean detector | Implements the classical Shiryaev-Roberts recurrence with the likelihood ratio of two Gaussian densities with a common standard deviation. The alternative is one specified change in mean; it is not a port of the historical prior-mixture mean detector. |
| Variance detector | Uses the same known-mean, specified scale model as one historical SPC method. The package computes the Gaussian likelihood ratio directly and applies a one-step recurrence in log space. It does not translate or reuse the historical matrix implementation. |
| Automatic screening | New code refits independent synthetic baselines and ranks the maximum of the two core models in both directions. It uses no additional historical detector. |
| Interface and tests | The CSV reader, command-line interface, tests and documentation were written for the new package. The detector tests independently enumerate candidate changes using normal densities. |
| Examples and benchmark | The examples use small synthetic CSV fixtures written for this package. The demo and benchmark generate their own synthetic inputs from documented seeds. No historical sample files are included. |

The [classical recurrence](https://arxiv.org/html/0904.3370v5) and the likelihood ratios used here are described in [methods and numeric limits](methods.md). The benchmark uses [Wilson intervals for proportions](https://itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

No historical MATLAB, R or Python files, archived source trees, or Git history are included. This note records the component origins and does not establish rights to distribute any of the historical material or grant a license to it.
