# Merc-benz-project


#Loading libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from xgboost import XGBRegressor
from sklearn.model_selection import cross_val_score
     

# Loading datasets
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')
     

test.info()
train.info()
     
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4209 entries, 0 to 4208
Columns: 377 entries, ID to X385
dtypes: int64(369), object(8)
memory usage: 12.1+ MB
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 4209 entries, 0 to 4208
Columns: 378 entries, ID to X385
dtypes: float64(1), int64(369), object(8)
memory usage: 12.1+ MB

test.head()
train.head()
     
ID	y	X0	X1	X2	X3	X4	X5	X6	X8	...	X375	X376	X377	X378	X379	X380	X382	X383	X384	X385
0	0	130.81	k	v	at	a	d	u	j	o	...	0	0	1	0	0	0	0	0	0	0
1	6	88.53	k	t	av	e	d	y	l	o	...	1	0	0	0	0	0	0	0	0	0
2	7	76.26	az	w	n	c	d	x	j	x	...	0	0	0	0	0	0	1	0	0	0
3	9	80.62	az	t	n	f	d	x	l	e	...	0	0	0	0	0	0	0	0	0	0
4	13	78.02	az	v	n	f	d	h	d	n	...	0	0	0	0	0	0	0	0	0	0
5 rows × 378 columns


# Separate features and target
X_train = train.drop(['ID', 'y'], axis=1)
y_train = train['y']
X_test = test.drop('ID', axis=1)
     

# Calculate variances only for numeric columns
variances = X_train.select_dtypes(include=np.number).var()

# Identify zero-variance columns
# We only consider columns that were included in the variance calculation
zero_var_cols = [col for col in variances.index if variances[col] == 0]

# Remove these columns from both train and test
X_train = X_train.drop(zero_var_cols, axis=1)
X_test = X_test.drop(zero_var_cols, axis=1)
     

# Check null values
print("Train nulls:\n", X_train.isnull().sum())
print("\nTest nulls:\n", X_test.isnull().sum())

# Check unique values
print("\nTrain unique value counts:")
for col in X_train.columns:
    print(f"{col}: {len(X_train[col].unique())}")

print("\nTest unique value counts:")
for col in X_test.columns:
    print(f"{col}: {len(X_test[col].unique())}")
     
Train nulls:
 X0      0
X1      0
X2      0
X3      0
X4      0
       ..
X380    0
X382    0
X383    0
X384    0
X385    0
Length: 364, dtype: int64

Test nulls:
 X0      0
X1      0
X2      0
X3      0
X4      0
       ..
X380    0
X382    0
X383    0
X384    0
X385    0
Length: 364, dtype: int64

Train unique value counts:
X0: 47
X1: 27
X2: 44
X3: 7
X4: 4
X5: 29
X6: 12
X8: 25
X10: 2
X12: 2
X13: 2
X14: 2
X15: 2
X16: 2
X17: 2
X18: 2
X19: 2
X20: 2
X21: 2
X22: 2
X23: 2
X24: 2
X26: 2
X27: 2
X28: 2
X29: 2
X30: 2
X31: 2
X32: 2
X33: 2
X34: 2
X35: 2
X36: 2
X37: 2
X38: 2
X39: 2
X40: 2
X41: 2
X42: 2
X43: 2
X44: 2
X45: 2
X46: 2
X47: 2
X48: 2
X49: 2
X50: 2
X51: 2
X52: 2
X53: 2
X54: 2
X55: 2
X56: 2
X57: 2
X58: 2
X59: 2
X60: 2
X61: 2
X62: 2
X63: 2
X64: 2
X65: 2
X66: 2
X67: 2
X68: 2
X69: 2
X70: 2
X71: 2
X73: 2
X74: 2
X75: 2
X76: 2
X77: 2
X78: 2
X79: 2
X80: 2
X81: 2
X82: 2
X83: 2
X84: 2
X85: 2
X86: 2
X87: 2
X88: 2
X89: 2
X90: 2
X91: 2
X92: 2
X94: 2
X95: 2
X96: 2
X97: 2
X98: 2
X99: 2
X100: 2
X101: 2
X102: 2
X103: 2
X104: 2
X105: 2
X106: 2
X108: 2
X109: 2
X110: 2
X111: 2
X112: 2
X113: 2
X114: 2
X115: 2
X116: 2
X117: 2
X118: 2
X119: 2
X120: 2
X122: 2
X123: 2
X124: 2
X125: 2
X126: 2
X127: 2
X128: 2
X129: 2
X130: 2
X131: 2
X132: 2
X133: 2
X134: 2
X135: 2
X136: 2
X137: 2
X138: 2
X139: 2
X140: 2
X141: 2
X142: 2
X143: 2
X144: 2
X145: 2
X146: 2
X147: 2
X148: 2
X150: 2
X151: 2
X152: 2
X153: 2
X154: 2
X155: 2
X156: 2
X157: 2
X158: 2
X159: 2
X160: 2
X161: 2
X162: 2
X163: 2
X164: 2
X165: 2
X166: 2
X167: 2
X168: 2
X169: 2
X170: 2
X171: 2
X172: 2
X173: 2
X174: 2
X175: 2
X176: 2
X177: 2
X178: 2
X179: 2
X180: 2
X181: 2
X182: 2
X183: 2
X184: 2
X185: 2
X186: 2
X187: 2
X189: 2
X190: 2
X191: 2
X192: 2
X194: 2
X195: 2
X196: 2
X197: 2
X198: 2
X199: 2
X200: 2
X201: 2
X202: 2
X203: 2
X204: 2
X205: 2
X206: 2
X207: 2
X208: 2
X209: 2
X210: 2
X211: 2
X212: 2
X213: 2
X214: 2
X215: 2
X216: 2
X217: 2
X218: 2
X219: 2
X220: 2
X221: 2
X222: 2
X223: 2
X224: 2
X225: 2
X226: 2
X227: 2
X228: 2
X229: 2
X230: 2
X231: 2
X232: 2
X234: 2
X236: 2
X237: 2
X238: 2
X239: 2
X240: 2
X241: 2
X242: 2
X243: 2
X244: 2
X245: 2
X246: 2
X247: 2
X248: 2
X249: 2
X250: 2
X251: 2
X252: 2
X253: 2
X254: 2
X255: 2
X256: 2
X257: 2
X258: 2
X259: 2
X260: 2
X261: 2
X262: 2
X263: 2
X264: 2
X265: 2
X266: 2
X267: 2
X269: 2
X270: 2
X271: 2
X272: 2
X273: 2
X274: 2
X275: 2
X276: 2
X277: 2
X278: 2
X279: 2
X280: 2
X281: 2
X282: 2
X283: 2
X284: 2
X285: 2
X286: 2
X287: 2
X288: 2
X291: 2
X292: 2
X294: 2
X295: 2
X296: 2
X298: 2
X299: 2
X300: 2
X301: 2
X302: 2
X304: 2
X305: 2
X306: 2
X307: 2
X308: 2
X309: 2
X310: 2
X311: 2
X312: 2
X313: 2
X314: 2
X315: 2
X316: 2
X317: 2
X318: 2
X319: 2
X320: 2
X321: 2
X322: 2
X323: 2
X324: 2
X325: 2
X326: 2
X327: 2
X328: 2
X329: 2
X331: 2
X332: 2
X333: 2
X334: 2
X335: 2
X336: 2
X337: 2
X338: 2
X339: 2
X340: 2
X341: 2
X342: 2
X343: 2
X344: 2
X345: 2
X346: 2
X348: 2
X349: 2
X350: 2
X351: 2
X352: 2
X353: 2
X354: 2
X355: 2
X356: 2
X357: 2
X358: 2
X359: 2
X360: 2
X361: 2
X362: 2
X363: 2
X364: 2
X365: 2
X366: 2
X367: 2
X368: 2
X369: 2
X370: 2
X371: 2
X372: 2
X373: 2
X374: 2
X375: 2
X376: 2
X377: 2
X378: 2
X379: 2
X380: 2
X382: 2
X383: 2
X384: 2
X385: 2

Test unique value counts:
X0: 49
X1: 27
X2: 45
X3: 7
X4: 4
X5: 32
X6: 12
X8: 25
X10: 2
X12: 2
X13: 2
X14: 2
X15: 2
X16: 2
X17: 2
X18: 2
X19: 2
X20: 2
X21: 2
X22: 2
X23: 2
X24: 2
X26: 2
X27: 2
X28: 2
X29: 2
X30: 2
X31: 2
X32: 2
X33: 2
X34: 2
X35: 2
X36: 2
X37: 2
X38: 2
X39: 2
X40: 2
X41: 2
X42: 2
X43: 2
X44: 2
X45: 2
X46: 2
X47: 2
X48: 2
X49: 2
X50: 2
X51: 2
X52: 2
X53: 2
X54: 2
X55: 2
X56: 2
X57: 2
X58: 2
X59: 2
X60: 2
X61: 2
X62: 2
X63: 2
X64: 2
X65: 2
X66: 2
X67: 2
X68: 2
X69: 2
X70: 2
X71: 2
X73: 2
X74: 2
X75: 2
X76: 2
X77: 2
X78: 2
X79: 2
X80: 2
X81: 2
X82: 2
X83: 2
X84: 2
X85: 2
X86: 2
X87: 2
X88: 2
X89: 2
X90: 2
X91: 2
X92: 2
X94: 2
X95: 2
X96: 2
X97: 2
X98: 2
X99: 2
X100: 2
X101: 2
X102: 2
X103: 2
X104: 2
X105: 2
X106: 2
X108: 2
X109: 2
X110: 2
X111: 2
X112: 2
X113: 2
X114: 2
X115: 2
X116: 2
X117: 2
X118: 2
X119: 2
X120: 2
X122: 2
X123: 2
X124: 2
X125: 2
X126: 2
X127: 2
X128: 2
X129: 2
X130: 2
X131: 2
X132: 2
X133: 2
X134: 2
X135: 2
X136: 2
X137: 2
X138: 2
X139: 2
X140: 2
X141: 2
X142: 2
X143: 2
X144: 2
X145: 2
X146: 2
X147: 2
X148: 2
X150: 2
X151: 2
X152: 2
X153: 2
X154: 2
X155: 2
X156: 2
X157: 2
X158: 2
X159: 2
X160: 2
X161: 2
X162: 2
X163: 2
X164: 2
X165: 2
X166: 2
X167: 2
X168: 2
X169: 2
X170: 2
X171: 2
X172: 2
X173: 2
X174: 2
X175: 2
X176: 2
X177: 2
X178: 2
X179: 2
X180: 2
X181: 2
X182: 2
X183: 2
X184: 2
X185: 2
X186: 2
X187: 2
X189: 2
X190: 2
X191: 2
X192: 2
X194: 2
X195: 2
X196: 2
X197: 2
X198: 2
X199: 2
X200: 2
X201: 2
X202: 2
X203: 2
X204: 2
X205: 2
X206: 2
X207: 2
X208: 2
X209: 2
X210: 2
X211: 2
X212: 2
X213: 2
X214: 2
X215: 2
X216: 2
X217: 2
X218: 2
X219: 2
X220: 2
X221: 2
X222: 2
X223: 2
X224: 2
X225: 2
X226: 2
X227: 2
X228: 2
X229: 2
X230: 2
X231: 2
X232: 2
X234: 2
X236: 2
X237: 2
X238: 2
X239: 2
X240: 2
X241: 2
X242: 2
X243: 2
X244: 2
X245: 2
X246: 2
X247: 2
X248: 2
X249: 2
X250: 2
X251: 2
X252: 2
X253: 2
X254: 2
X255: 2
X256: 2
X257: 1
X258: 1
X259: 2
X260: 2
X261: 2
X262: 2
X263: 2
X264: 2
X265: 2
X266: 2
X267: 2
X269: 2
X270: 2
X271: 2
X272: 2
X273: 2
X274: 2
X275: 2
X276: 2
X277: 2
X278: 2
X279: 2
X280: 2
X281: 2
X282: 2
X283: 2
X284: 2
X285: 2
X286: 2
X287: 2
X288: 2
X291: 2
X292: 2
X294: 2
X295: 1
X296: 1
X298: 2
X299: 2
X300: 2
X301: 2
X302: 2
X304: 2
X305: 2
X306: 2
X307: 2
X308: 2
X309: 2
X310: 2
X311: 2
X312: 2
X313: 2
X314: 2
X315: 2
X316: 2
X317: 2
X318: 2
X319: 2
X320: 2
X321: 2
X322: 2
X323: 2
X324: 2
X325: 2
X326: 2
X327: 2
X328: 2
X329: 2
X331: 2
X332: 2
X333: 2
X334: 2
X335: 2
X336: 2
X337: 2
X338: 2
X339: 2
X340: 2
X341: 2
X342: 2
X343: 2
X344: 2
X345: 2
X346: 2
X348: 2
X349: 2
X350: 2
X351: 2
X352: 2
X353: 2
X354: 2
X355: 2
X356: 2
X357: 2
X358: 2
X359: 2
X360: 2
X361: 2
X362: 2
X363: 2
X364: 2
X365: 2
X366: 2
X367: 2
X368: 2
X369: 1
X370: 2
X371: 2
X372: 2
X373: 2
X374: 2
X375: 2
X376: 2
X377: 2
X378: 2
X379: 2
X380: 2
X382: 2
X383: 2
X384: 2
X385: 2

# Select only numerical columns before scaling
X_train_numeric = X_train.select_dtypes(include=np.number)
X_test_numeric = X_test.select_dtypes(include=np.number)

X_train_scaled = scaler.fit_transform(X_train_numeric)
X_test_scaled = scaler.transform(X_test_numeric)

# Determine optimal number of components (retain 95% variance)
pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print(f"Original features: {X_train.shape[1]}")
print(f"Reduced features: {X_train_pca.shape[1]}")
     
Original features: 364
Reduced features: 144

# Initialize XGBoost regressor
xgb = XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.9,
    colsample_bytree=0.8,
    random_state=42
)

# Cross-validation
scores = cross_val_score(xgb, X_train_pca, y_train, cv=5, scoring='r2')
print(f"Cross-validation R2 scores: {scores}")
print(f"Mean R2: {np.mean(scores)}")

# Train final model
xgb.fit(X_train_pca, y_train)

# Predict on test set
y_pred = xgb.predict(X_test_pca)
     
Cross-validation R2 scores: [0.48755818 0.39076749 0.51224298 0.45928055 0.51364488]
Mean R2: 0.47269881509272366

# Create submission file
submission = pd.DataFrame({'ID': test['ID'], 'y': y_pred})
submission.to_csv('submission.csv', index=False)
     

import matplotlib.pyplot as plt
from xgboost import plot_importance

# Retrain on original features to get importance
xgb.fit(X_train_scaled, y_train)
plt.figure(figsize=(10, 20))
plot_importance(xgb, max_num_features=30)
plt.show()
     
<Figure size 1000x2000 with 0 Axes>
