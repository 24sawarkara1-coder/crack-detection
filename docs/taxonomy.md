# Taxonomy v1

## Project classes
| ID | Class | Meaning |
|----|-------|---------|
| 0 | background | no defect |
| 1 | crack | any visible crack line |

## Label mapping
| Project class | CODEBRIM | SDNET2018 | Crack500 / CFD / DeepCrack | Field set |
|---|---|---|---|---|
| crack | Crack | Cracked | white pixel (255) | mask 255 |
| background | no box | Non-cracked | black pixel (0) | mask 0 |
| not used in v1 | Spallation, Corrosion, etc. | - | - | - |

## Mask rules
- Single-channel PNG, values 0 or 255 only
- 255 = crack, 0 = background
- Mask has same name as image: field_0001.jpg -> field_0001.png

## What counts as a crack
- YES: thin dark line, branching cracks, hairline cracks
- NO: construction joints, paint lines, stains, shadows, pen marks

## Field photo naming
field_0001.jpg, field_0002.jpg, ...
