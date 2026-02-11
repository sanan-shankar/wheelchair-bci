# wheelchair-bci

Third year I-Explore / ML project.

Idea: read motor imagery off the scalp with EEG and use it to drive a powered
wheelchair. Someone imagines squeezing their left fist and the chair turns left.

Dataset: PhysioNet EEG Motor Movement/Imagery Database (eegmmidb), 109 subjects,
14 recordings each, 64 channels at 160 Hz.

Five classes: rest, left fist, right fist, both fists, both feet.

- [pitch](docs/pitch.md) - why, and who it is for
- [dataset notes](docs/dataset-notes.md) - what is actually in the EDF files
- `site/` - project pitch page

TODO
- [x] download the data
- [x] work out what is actually in the EDF files
- [ ] get any classifier working at all
- [ ] make it work on people it has never seen before
