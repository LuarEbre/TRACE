# XGBoost

## Functioning

## Training

### 1. Run
Features: 
- x, y, vx, vy, heading, ax, ay, length

Output:
- lane change soon

Datasets:
- 03-processed test file
- rest is training data

Output:
Choosen threshold:  0.5
[[277107    805]
 [   575   2151]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.73      0.79      0.76      2726

    accuracy                           1.00    280638
   macro avg       0.86      0.89      0.88    280638
weighted avg       1.00      1.00      1.00    280638

### 2. Run
- change threshold to 0.7

Output:
Choosen threshold:  0.7
[[277677    235]
 [  1304   1422]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.86      0.52      0.65      2726

    accuracy                           0.99    280638
   macro avg       0.93      0.76      0.82    280638
weighted avg       0.99      0.99      0.99    280638

### 3. Run
- add validation set

[0]     validation-aucpr:0.57595
[25]    validation-aucpr:0.67727
[50]    validation-aucpr:0.69274
[75]    validation-aucpr:0.69616
[89]    validation-aucpr:0.69590
Choosen threshold:  0.21368572
[[276267   1645]
 [   371   2355]]
              precision    recall  f1-score   support

           0       1.00      0.99      1.00    277912
           1       0.59      0.86      0.70      2726

    accuracy                           0.99    280638
   macro avg       0.79      0.93      0.85    280638
weighted avg       0.99      0.99      0.99    280638

### 4. Run
- add more features
- preceding_dx, preceding_dvx, following_dx, following_dvx
- leftPreceding_dx, leftPreceding_dvx, leftFollowing_dx, leftFollwing_dvx
- rightPreceding_dx, rightPreceding_dvx, rightFollowing_dx, rightFollowing_dvx

[0]     validation-aucpr:0.65636
[25]    validation-aucpr:0.79905
[50]    validation-aucpr:0.82630
[75]    validation-aucpr:0.84337
[100]   validation-aucpr:0.84502
[125]   validation-aucpr:0.84774
[150]   validation-aucpr:0.85154
[175]   validation-aucpr:0.85393
[200]   validation-aucpr:0.85661
[225]   validation-aucpr:0.86046
[250]   validation-aucpr:0.86379
[275]   validation-aucpr:0.86534
[299]   validation-aucpr:0.86711
Choosen threshold:  0.35293016
[[277263    649]
 [   210   2516]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.79      0.92      0.85      2726

    accuracy                           1.00    280638
   macro avg       0.90      0.96      0.93    280638
weighted avg       1.00      1.00      1.00    280638

### 5. Run
- more weight for positive values

[0]     validation-aucpr:0.38389
[25]    validation-aucpr:0.67425
[50]    validation-aucpr:0.70162
[75]    validation-aucpr:0.77540
[100]   validation-aucpr:0.81555
[125]   validation-aucpr:0.82670
[146]   validation-aucpr:0.82088
Choosen threshold:  0.9766135
[[277217    695]
 [   238   2488]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.78      0.91      0.84      2726

    accuracy                           1.00    280638
   macro avg       0.89      0.96      0.92    280638
weighted avg       1.00      1.00      1.00    280638

### 6. Run
- adding one more test dataset

[0]     validation-aucpr:0.40692
[25]    validation-aucpr:0.67120
[50]    validation-aucpr:0.70232
[75]    validation-aucpr:0.76748
[100]   validation-aucpr:0.81908
[125]   validation-aucpr:0.82897
[150]   validation-aucpr:0.82422
[169]   validation-aucpr:0.82236
Choosen threshold:  0.9737898
[[648492   1775]
 [   719   5316]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    650267
           1       0.75      0.88      0.81      6035

    accuracy                           1.00    656302
   macro avg       0.87      0.94      0.90    656302
weighted avg       1.00      1.00      1.00    656302

### 7. Run 
- only one test set, two val sets

[0]     validation-aucpr:0.42000
[25]    validation-aucpr:0.67628
[50]    validation-aucpr:0.71741
[75]    validation-aucpr:0.78048
[100]   validation-aucpr:0.83008
[125]   validation-aucpr:0.84027
[150]   validation-aucpr:0.84082
[175]   validation-aucpr:0.84525
[200]   validation-aucpr:0.84981
[225]   validation-aucpr:0.85194
[250]   validation-aucpr:0.85470
[275]   validation-aucpr:0.85761
[299]   validation-aucpr:0.85926
Choosen threshold:  0.9784636
[[277296    616]
 [   124   2602]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.81      0.95      0.88      2726

    accuracy                           1.00    280638
   macro avg       0.90      0.98      0.94    280638
weighted avg       1.00      1.00      1.00    280638


### 8. Run
- three val sets

[0]     validation-aucpr:0.41763
[25]    validation-aucpr:0.66870
[50]    validation-aucpr:0.71983
[75]    validation-aucpr:0.79061
[100]   validation-aucpr:0.84193
[125]   validation-aucpr:0.86073
[150]   validation-aucpr:0.86514
[175]   validation-aucpr:0.87153
[200]   validation-aucpr:0.87647
[225]   validation-aucpr:0.87984
[250]   validation-aucpr:0.88390
[275]   validation-aucpr:0.88618
[299]   validation-aucpr:0.88895
Choosen threshold:  0.9828364
[[277409    503]
 [   135   2591]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.84      0.95      0.89      2726

    accuracy                           1.00    280638
   macro avg       0.92      0.97      0.94    280638
weighted avg       1.00      1.00      1.00    280638

### 9. Run
- four val sets

[0]     validation-aucpr:0.39418
[25]    validation-aucpr:0.65184
[50]    validation-aucpr:0.70208
[75]    validation-aucpr:0.77304
[100]   validation-aucpr:0.82461
[125]   validation-aucpr:0.84738
[150]   validation-aucpr:0.85679
[175]   validation-aucpr:0.86339
[200]   validation-aucpr:0.86880
[225]   validation-aucpr:0.87326
[250]   validation-aucpr:0.87547
[275]   validation-aucpr:0.87860
[299]   validation-aucpr:0.87996
Choosen threshold:  0.9834489
[[277307    605]
 [   201   2525]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    277912
           1       0.81      0.93      0.86      2726

    accuracy                           1.00    280638
   macro avg       0.90      0.96      0.93    280638
weighted avg       1.00      1.00      1.00    280638

### 10. Run
- draw random data sets

Test file: 41_processed.csv
Validation files: ['08_processed.csv', '02_processed.csv', '48_processed.csv']
[0]     validation-aucpr:0.41455
[25]    validation-aucpr:0.68551
[50]    validation-aucpr:0.71429
[75]    validation-aucpr:0.79944
[100]   validation-aucpr:0.85042
[125]   validation-aucpr:0.86766
[150]   validation-aucpr:0.87828
[175]   validation-aucpr:0.88529
[200]   validation-aucpr:0.89066
[225]   validation-aucpr:0.89169
[250]   validation-aucpr:0.89523
[275]   validation-aucpr:0.89772
[299]   validation-aucpr:0.89930
Choosen threshold:  0.9850248
[[711772   1193]
 [  2258   4371]]
              precision    recall  f1-score   support

           0       1.00      1.00      1.00    712965
           1       0.79      0.66      0.72      6629

    accuracy                           1.00    719594
   macro avg       0.89      0.83      0.86    719594
weighted avg       0.99      1.00      0.99    719594

### 11. Run
- multiple trainings over random datasets

Data dir exists: True
Files found: 60
Example: [PosixPath('data/translated/highD/01_processed.csv'), PosixPath('data/translated/highD/02_processed.csv'), PosixPath('data/translated/highD/03_processed.csv')]
train=56 val=3 test=41_processed.csv

Confusion matrix (test)
        pred 0      pred 1
actual 0         711,459       1,506
actual 1           1,422       5,207
Run 0: val AUCPR 0.92936, test F1 0.78
train=56 val=3 test=03_processed.csv

Confusion matrix (test)
        pred 0      pred 1
actual 0         277,485         427
actual 1             192       2,534
Run 1: val AUCPR 0.93987, test F1 0.89
train=56 val=3 test=27_processed.csv

Confusion matrix (test)
        pred 0      pred 1
actual 0         880,683         785
actual 1             628       5,569
Run 2: val AUCPR 0.92775, test F1 0.89
Test F1 accross 3 runs: 0.853 ± 0.051

