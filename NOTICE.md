# Attribution and distribution boundaries

The MN-P contributors use the [MIT + NO CLAUDE License 1.0](https://github.com/the-shop/mitnc/blob/main/versions/MITNC-1.0/LICENSE) for their own contributions, including the release tooling. See [LICENSE](LICENSE). This is a source-available license with a party-specific exclusion. It is outside the [OSI Open Source Definition](https://opensource.org/osd). The exclusions apply only to rights the contributors can grant. Existing third-party rights remain with the respective rightsholders.

## Implementation references

- The graph layers in [aasist.py](src/mnp/aasist.py) implement the W2V2-AASIST backend. The research implementation adapted its graph blocks from [Codecfake](https://github.com/xieyuankun/Codecfake), following [AASIST](https://github.com/clovaai/aasist) and [SSL anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing). Retain the upstream [NAVER](licenses/aasist.txt) and [Hemlata](licenses/ssl.txt) MIT notices. The Codecfake repository states dataset terms separately. Confirm the scope of permission for any additional Codecfake-specific code before redistribution.
- The 10-layer MoEF in [model.py](src/mnp/model.py) follows the FAD / MoEF design with an adapted layer set, pooled residual projection and two-view gate. The [Table 2 baseline](src/mnp/baselines/models.py) uses the 24-source FAD variant. See the [FAD notice](licenses/fad.txt).
- [nes2net.py](src/mnp/nes2net.py) implements the nested TDNN backend for the matched one-logit comparison and the two-logit W2V2-Nes2Net baseline. The [Nes2Net project’s license statement](https://github.com/Liu-Tianchi/Nes2Net#license-and-usage) identifies [Apache 2.0](licenses/apache.txt). This variant accepts the fused sequence from MN-P and omits upstream training and augmentation pipelines.
- The [comparison models](src/mnp/baselines/models.py) include the paper’s XLS-R-SLS adaptation. See the [SLS reference implementation](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF) and [implementation notes](docs/baselines.md). Confirm permission for any code taken from the reference implementation before redistribution. The paper-specific sampling and optimization rules are in [optimization.py](src/mnp/baselines/optimization.py).
- The B4 extractor uses [PyWORLD](https://github.com/JeremyCCHsu/Python-Wrapper-for-World-Vocoder) and B5 uses [EnCodec](https://github.com/facebookresearch/encodec). Obtain these packages and the EnCodec weights separately.
- [XLS-R-300M](https://huggingface.co/facebook/wav2vec2-xls-r-300m) and [Demucs](https://github.com/facebookresearch/demucs) are separate projects. Obtain their weights directly from their providers. The source distribution contains no pretrained weights.

## Data and artifacts

The GitHub source distribution excludes audio, per-utterance features, run logs and detector weights. The [Model](https://huggingface.co/JiajunX/MN-P) and [Dataset](https://huggingface.co/datasets/JiajunX/MN-P-Reproduction) are the companion repositories. The Dataset includes `05-audio` with processed test recordings and HTDemucs no-vocals residuals. The software license does not grant redistribution rights for a corpus or any third-party content. Check the terms of each separately supplied artifact.

- ASVspoof 2019 LA, Yamagishi et al. (2019), University of Edinburgh, [dataset record](https://doi.org/10.7488/ds/2555). The [database license](https://datashare.ed.ac.uk/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/download) distinguishes database rights from rights in individual recordings.
- Xie et al., [Codecfake](https://github.com/xieyuankun/Codecfake). The [data release](https://zenodo.org/records/13838106) specifies [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Use authorized local copies. The preparation scripts operate locally. Do not assume the right to share transformed recordings, residual stems, matrices or derived models.

## Research use, copyright and contact

All data in the MN-P release are intended **only for non-commercial academic research and reproduction of the paper’s experiments**. Rights in the original recordings and annotations remain with their respective rights holders. Users must comply with the terms of each source dataset. This statement does not change the upstream terms or claim that permission to redistribute processed material has been obtained.

- **ASVspoof 2019 LA.** J. Yamagishi et al., [ASVspoof 2019 Challenge database](https://doi.org/10.7488/ds/2555), University of Edinburgh, 2019. See M. Todisco et al., [ASVspoof 2019: Future Horizons in Spoofed and Fake Audio Detection](https://doi.org/10.21437/Interspeech.2019-2249), Interspeech 2019. The [Open Data Commons Attribution License](https://datashare.ed.ac.uk/server/api/core/bitstreams/60c7de6d-37d3-45c1-b52e-9f18b0338e47/content) addresses database rights. Individual recordings may carry separate rights.
- **Codecfake.** Y. Xie et al., [The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio](https://doi.org/10.1109/TASLPRO.2025.3525966), IEEE TASLP 33, 386–400, 2025. The [official dataset release](https://zenodo.org/records/13838106) specifies [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). It requires attribution and non-commercial use and restricts sharing adapted material. Do not assume that this license permits redistribution of transformed recordings or separated stems.

The audio comes from these two public corpora. MN-P converts it to mono, resamples as needed to 16 kHz, crops or repeats to four seconds and stores PCM16 WAVs. HTDemucs separation produces additional no-vocals waveforms for MN-S. The test package includes both processed recordings and those residuals.

Rights holders who believe material infringes their rights should contact **Jiajun Xu (primary contact)** at [jiajunx.cv@gmail.com](mailto:jiajunx.cv@gmail.com) with the affected files and supporting information. We will promptly investigate and remove the relevant material where appropriate. This review and removal procedure does not establish redistribution permission.

For the underlying experiments and references, see [Xu, Li and Zhang (2026)](https://arxiv.org/abs/2609.33375).
