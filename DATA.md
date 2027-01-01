# Data in this folder

The code is under the MIT license (`LICENSE`). These files are not code. They are made from the Vesuvius Challenge's open data and keep its license, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/):

| Files | Made from |
| --- | --- |
| `sample/first/*.npz` | Part of a trace of PHerc. 332 that HerculeX made from the published sheet prediction |
| `sample/second/*.npz` | The same part, traced from the published lasagna field |
| `rolls.json` | The middle line of each roll, set beforehand on the published scans of PHerc. 332, 1299, 1451 and 1545 |
| `pictures/*.jpg` | One slice of the scan of PHerc. 1451 with points of the sheets drawn on it |

The changes made: cut to the parts shown, positions rounded to an eighth of a voxel, brightness stretched, points drawn on top.

Source: Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge. https://scrollprize.org/data

EduceLab-Scrolls citation: Stephen Parsons, C. Seth Parker, Christy Chapman, Mami Hayashida, and W. Brent Seales. 2023. *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri Using X-ray CT.* arXiv:2304.02084. https://arxiv.org/abs/2304.02084

`known/` is made from [ATLAS-30K](https://huggingface.co/datasets/Qualzz20/ATLAS-30K) by Qualzz20 and stays under its MIT license, see `known/LICENSE`. Changed: every fourth position each way is kept, and the pieces of PHerc. 1451 were moved to the scan that the sheets were traced on.

The scans themselves aren't in this folder. `count_jumps.py` reads them from the public store.
