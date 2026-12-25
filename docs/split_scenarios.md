# Split scenarios: how data can leak

**Status:** built in Phase 3, except where a row says otherwise. See
`src/imageset_audit/duplicates.py` and `leakage.py`.

**Leakage** means the test set contains information the model already saw in
training. The test score then looks better than it should.

The right way to split depends on one question: *what will be new when the model
is really used?* If it will see new patients, the test set needs new patients.

## 1. Leaks we can find from the images alone

| Scenario | Example | How the tool will look for it |
|---|---|---|
| Exact copy | The same file is in train and test | File hash |
| Same pixels, different file | A PNG copy of a BMP image, or changed metadata | Hash of the decoded pixels |
| Near-duplicate | Resized, recompressed or slightly brighter copy | Perceptual hash, then embeddings |
| Augmented copy | Images were flipped or rotated *before* the split | Hashes of flipped and rotated versions |
| Crop or overlapping tile | Two crops of one large photo | Embeddings; weaker evidence, so a human must confirm |
| Similar video frames | Frame 10 in train, frame 11 in test | Near-duplicates, plus a video ID if there is one |

## 2. Leaks that need extra information (metadata)

Two scans of one patient can look very different, so images alone cannot prove
this kind of leak. The tool needs an ID for each image, from a CSV column or from
a pattern in the file path. One general "group" check covers all of these:

| Group | Typical data |
|---|---|
| Patient or subject | Medical images, faces |
| Study, visit or lesion | Several images from one examination |
| Video, burst or sequence | Video frames, camera traps |
| Source image or slide | Tiles from one large image |
| Object, product or plant | Many photos of one item |
| Location | Satellite or street images |
| Site, scanner or camera | Data from several hospitals or devices |

- **Several levels at once:** a dataset can have patient *and* hospital IDs. Each
  level is checked and reported separately.
- **Not every overlap is an error.** The same hospital in train and test is normal,
  unless the authors claim to test on new hospitals. The user says which groups
  must stay separate; the others are reported as information only.
- **Wrong IDs:** the same image can appear under two patient IDs. Then a split by
  ID still leaks. The tool reports duplicate pairs with different IDs, and its
  suggested split keeps both IDs together.
- **Time:** if the model must predict the future, test images should be newer than
  training images. This needs a date for each image.

## 3. Ways a dataset can be split

| Layout | What the tool should do |
|---|---|
| Train / validation / test | Check every pair of splits |
| Train / test only | Check the one pair |
| Any split names, or several test sets | Check every pair, whatever the names are |
| Cross-validation (k folds) | Check that no group or duplicate sits in two folds |
| No split yet | Report duplicate groups, and suggest a safe split |
| Several releases of one dataset | Check each release separately |

## 4. Other problems in a split

- The same image has different labels in different places.
- A class is missing from a split, or class shares differ strongly between splits.
- A split is empty or very small.
- An image listed in the CSV is missing, or a file is not listed.
- Some images have no group ID. The report must give the number, because those
  images could not be checked.

## What the tool must never claim

No tool can prove that a dataset has no leakage. For every scenario, the report
must use one of four answers:

1. **Problem found**, with the evidence.
2. **Please review**: weak evidence that a human must look at.
3. **No problem found**, with the method and threshold used.
4. **Could not check**, with the reason, such as "no patient IDs were given".
