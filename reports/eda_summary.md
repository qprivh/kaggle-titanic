# Titanic EDA Summary

## Dataset Shape

- Train rows: 891
- Test rows: 418
- Train columns: 12
- Test columns: 11

## Target Distribution

| Survived | count |
| --- | --- |
| 0 | 549 |
| 1 | 342 |

## Missing Values - Train

| index | missing_values |
| --- | --- |
| PassengerId | 0 |
| Survived | 0 |
| Pclass | 0 |
| Name | 0 |
| Sex | 0 |
| Age | 177 |
| SibSp | 0 |
| Parch | 0 |
| Ticket | 0 |
| Fare | 0 |
| Cabin | 687 |
| Embarked | 2 |

## Missing Values - Test

| index | missing_values |
| --- | --- |
| PassengerId | 0 |
| Pclass | 0 |
| Name | 0 |
| Sex | 0 |
| Age | 86 |
| SibSp | 0 |
| Parch | 0 |
| Ticket | 0 |
| Fare | 1 |
| Cabin | 327 |
| Embarked | 0 |

## Survival By Sex

| Sex | passengers | survival_rate |
| --- | --- | --- |
| female | 314 | 0.742 |
| male | 577 | 0.189 |

## Survival By Passenger Class

| Pclass | passengers | survival_rate |
| --- | --- | --- |
| 1 | 216 | 0.63 |
| 2 | 184 | 0.473 |
| 3 | 491 | 0.242 |

## Numeric Summary

| index | Age | Fare | SibSp | Parch |
| --- | --- | --- | --- | --- |
| count | 714.0 | 891.0 | 891.0 | 891.0 |
| mean | 29.7 | 32.2 | 0.52 | 0.38 |
| std | 14.53 | 49.69 | 1.1 | 0.81 |
| min | 0.42 | 0.0 | 0.0 | 0.0 |
| 25% | 20.12 | 7.91 | 0.0 | 0.0 |
| 50% | 28.0 | 14.45 | 0.0 | 0.0 |
| 75% | 38.0 | 31.0 | 1.0 | 0.0 |
| max | 80.0 | 512.33 | 8.0 | 6.0 |

## Main Notes

- Sex and passenger class are strong predictors.
- Age, Cabin, and Embarked contain missing values and need preprocessing.
- Family-related columns can be combined into FamilySize and IsAlone.
- Name contains useful title information such as Mr, Mrs, Miss, Master.