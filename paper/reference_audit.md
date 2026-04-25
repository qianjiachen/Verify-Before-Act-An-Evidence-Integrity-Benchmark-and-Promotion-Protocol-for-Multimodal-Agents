# Reference audit

Date: 2026-04-26

Scope: `paper/latex/references.bib` and all citation keys used by `paper/latex/main.tex`.

Result: all 40 bibliography entries are real, reachable through at least one primary or canonical scholarly source, and used in the paper. No fabricated or missing reference was found.

## Checks performed

- Citation integrity: 40 BibTeX entries, 40 cited keys, no missing keys, no unused keys.
- DOI metadata: checked via Crossref for ACM, IEEE, ACL, MDPI, Now Publishers, Elsevier, ISCA, CVPR/ICCV, and NeurIPS/Curran DOI records.
- Preprint metadata: checked arXiv IDs, titles, authors, years, and primary classes.
- Venue metadata: checked OpenReview records for ICLR/NeurIPS/workshop entries.
- Proceedings pages: checked NeurIPS, PMLR, CVF OpenAccess, ACL Anthology, ISCA Archive, IEEE/DOI, MDPI, and ScienceDirect/Elsevier where applicable.

## Corrections made

- `jung2021aasist`: changed the BibTeX author field to comma-form names so BibTeX correctly renders `Jung et al.` instead of misparsing hyphenated given names as `weon Jung et al.`.

## Verified entries

| Key | Status | Primary/canonical sources |
| --- | --- | --- |
| `debenedetti2024agentdojo` | Verified | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/97091a5177d8dc64b1da8bf3e1f6fb54-Abstract-Datasets_and_Benchmarks_Track.html), [DOI](https://doi.org/10.52202/079017-2636), [arXiv](https://arxiv.org/abs/2406.13352) |
| `andriushchenko2024agentharm` | Verified | [OpenReview](https://openreview.net/forum?id=AC5n7xHuR1) |
| `chen2024agentpoison` | Verified | [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb113910e9c3f6242541c1652e30dfd6-Abstract-Conference.html), [DOI](https://doi.org/10.52202/079017-4136), [arXiv](https://arxiv.org/abs/2407.12784) |
| `evtimov2025wasp` | Verified | [OpenReview](https://openreview.net/forum?id=Ip1cCUAllL), [arXiv](https://arxiv.org/abs/2504.18575) |
| `gu2024mllmguard` | Verified | [OpenReview](https://openreview.net/forum?id=k4tuZmvSnl), [arXiv](https://arxiv.org/abs/2406.07594) |
| `palaskar2025jointmmsafe` | Verified | [OpenReview](https://openreview.net/forum?id=FlhWkxIBS0) |
| `peng2026jalmbench` | Verified | [OpenReview](https://openreview.net/forum?id=DJkQ236C8B), [arXiv](https://arxiv.org/abs/2505.17568) |
| `li2025audiotrust` | Verified | [OpenReview](https://openreview.net/forum?id=E823AY0taq), [arXiv](https://arxiv.org/abs/2505.16211) |
| `geifman2017selective` | Verified | [NeurIPS](https://papers.nips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) |
| `madras2018predict` | Verified | [NeurIPS](https://papers.nips.cc/paper_files/paper/2018/hash/09d37c08f7b129e96277388757530c72-Abstract.html) |
| `mozannar2020defer` | Verified | [PMLR](https://proceedings.mlr.press/v119/mozannar20b.html) |
| `dearteaga2020hitl` | Verified | [DOI](https://doi.org/10.1145/3313831.3376638), Crossref metadata |
| `kleij2022decisionsupport` | Verified | [DOI](https://doi.org/10.1016/j.cose.2021.102535), [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S016740482100359X), Crossref metadata |
| `tilbury2024socautomation` | Verified | [MDPI](https://www.mdpi.com/2624-800X/4/3/20), [DOI](https://doi.org/10.3390/jcp4030020) |
| `liu2024forgerygpt` | Verified | [arXiv](https://arxiv.org/abs/2410.10238) |
| `he2025gptforensics` | Verified | [arXiv](https://arxiv.org/abs/2504.11686) |
| `guo2025rethinkingvlm` | Verified | [CVF OpenAccess](https://openaccess.thecvf.com/content/CVPR2025/html/Guo_Rethinking_Vision-Language_Model_in_Face_Forensics_Multi-Modal_Interpretable_Forged_Face_CVPR_2025_paper.html), [DOI](https://doi.org/10.1109/CVPR52734.2025.00019) |
| `angelopoulos2023conformal` | Verified | [DOI](https://doi.org/10.1561/2200000101), Crossref metadata |
| `bates2021rcps` | Verified | [DOI](https://doi.org/10.1145/3478535), Crossref metadata |
| `angelopoulos2021ltt` | Verified | [arXiv](https://arxiv.org/abs/2110.01052) |
| `angelopoulos2024crc` | Verified | [OpenReview](https://openreview.net/forum?id=33XGfHLtZg) |
| `hendrycks2017baseline` | Verified | [OpenReview](https://openreview.net/forum?id=Hkg4TI9xl), [arXiv](https://arxiv.org/abs/1610.02136) |
| `liu2020energy` | Verified | [NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/f5496252609c43eb8a3d147ab9b9c006-Abstract.html) |
| `cozzolino2020noiseprint` | Verified | [IEEE Xplore](https://ieeexplore.ieee.org/document/8713898), [DOI](https://doi.org/10.1109/TIFS.2019.2916364) |
| `hao2021transforensics` | Verified | [CVF OpenAccess](https://openaccess.thecvf.com/content/ICCV2021/html/Hao_TransForensics_Image_Forgery_Localization_With_Dense_Self-Attention_ICCV_2021_paper.html), [DOI](https://doi.org/10.1109/ICCV48922.2021.01478), [arXiv](https://arxiv.org/abs/2108.03871) |
| `rossler2019faceforensicspp` | Verified | [CVF OpenAccess](https://openaccess.thecvf.com/content_ICCV_2019/html/Rossler_FaceForensics_Learning_to_Detect_Manipulated_Facial_Images_ICCV_2019_paper.html), [DOI](https://doi.org/10.1109/ICCV.2019.00009) |
| `dolhansky2020dfdc` | Verified | [arXiv](https://arxiv.org/abs/2006.07397) |
| `jung2021aasist` | Verified | [DOI](https://doi.org/10.1109/ICASSP43922.2022.9747766), [arXiv](https://arxiv.org/abs/2110.01200) |
| `tak2020rawnet2` | Verified | [DOI](https://doi.org/10.1109/ICASSP39728.2021.9414234), [arXiv](https://arxiv.org/abs/2011.01108) |
| `papadopoulos2023verite` | Verified | [arXiv](https://arxiv.org/abs/2304.14133) |
| `papadopoulos2023reddot` | Verified | [arXiv](https://arxiv.org/abs/2311.09939) |
| `akhtar2023multimodal` | Verified | [ACL Anthology](https://aclanthology.org/2023.findings-emnlp.361/), [DOI](https://doi.org/10.18653/v1/2023.findings-emnlp.361) |
| `ou2025beyond` | Verified | [arXiv](https://arxiv.org/abs/2505.03135) |
| `shopnil2025mirage` | Verified | [arXiv](https://arxiv.org/abs/2510.17590) |
| `xu2025agentfact` | Verified | [arXiv](https://arxiv.org/abs/2512.22933) |
| `das2025generalizable` | Verified | [ISCA Archive](https://www.isca-archive.org/interspeech_2025/das25_interspeech.html), [DOI](https://doi.org/10.21437/Interspeech.2025-1555) |
| `tran2025multilevel` | Verified | [arXiv](https://arxiv.org/abs/2509.03409) |
| `singh2026mmaragt` | Verified | [arXiv](https://arxiv.org/abs/2602.21447) |
| `qian2026zeropermission` | Verified | [arXiv](https://arxiv.org/abs/2601.12349) |
| `ding2026adversarialprompt` | Verified | [arXiv](https://arxiv.org/abs/2603.29418) |

## Notes

- The Crossref metadata for the NeurIPS/Curran DOI records of `debenedetti2024agentdojo` and `chen2024agentpoison` uses a different author order from the official NeurIPS pages and arXiv records. The BibTeX keeps the official NeurIPS/arXiv author order.
- Automated GET requests to a few DOI or publisher pages returned 403 due bot protection, but the corresponding DOI records were validated through Crossref and/or publisher metadata.
- The arXiv batch API defaults can omit records unless `max_results` is increased; direct arXiv checks confirmed the late-2025 and 2026 arXiv IDs.
