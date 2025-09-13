# 1. Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, ShuffleSplit, cross_val_score, GridSearchCV
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error
import pickle, json

# 2. Load and preview dataset
dataset = pd.read_csv('Bengaluru_House_Data.csv')
dataset.drop(['area_type', 'society', 'availability', 'balcony'], axis=1, inplace=True)
dataset.dropna(inplace=True)

# 3. Feature Engineering
dataset['bhk'] = dataset['size'].apply(lambda x: int(x.split(' ')[0]))
def convert_sqft_to_num(x):
    try:
        if '-' in x:
            tokens = x.split('-')
            return (float(tokens[0]) + float(tokens[1])) / 2
        return float(x)
    except:
        return None
dataset['total_sqft'] = dataset['total_sqft'].apply(convert_sqft_to_num)
dataset.dropna(inplace=True)

dataset['price_per_sqft'] = dataset['price'] * 100000 / dataset['total_sqft']

dataset['location'] = dataset['location'].apply(lambda x: x.strip())
location_stats = dataset['location'].value_counts()
dataset['location'] = dataset['location'].apply(lambda x: 'other' if location_stats[x] <= 10 else x)

# 4. Outlier Removal
dataset = dataset[~(dataset['total_sqft'] / dataset['bhk'] < 300)]

def remove_pps_outliers(df):
    df_out = pd.DataFrame()
    for key, subdf in df.groupby('location'):
        m, st = subdf['price_per_sqft'].mean(), subdf['price_per_sqft'].std()
        reduced_df = subdf[(subdf['price_per_sqft'] > (m - st)) & (subdf['price_per_sqft'] <= (m + st))]
        df_out = pd.concat([df_out, reduced_df], ignore_index=True)
    return df_out

dataset = remove_pps_outliers(dataset)

def remove_bhk_outliers(df):
    exclude_indices = np.array([])
    for location, location_df in df.groupby('location'):
        bhk_stats = {}
        for bhk, bhk_df in location_df.groupby('bhk'):
            bhk_stats[bhk] = {
                'mean': bhk_df['price_per_sqft'].mean(),
                'std': bhk_df['price_per_sqft'].std(),
                'count': bhk_df.shape[0]
            }
        for bhk, bhk_df in location_df.groupby('bhk'):
            stats = bhk_stats.get(bhk - 1)
            if stats and stats['count'] > 5:
                exclude_indices = np.append(
                    exclude_indices,
                    bhk_df[bhk_df['price_per_sqft'] < stats['mean']].index.values
                )
    return df.drop(exclude_indices, axis='index')

dataset = remove_bhk_outliers(dataset)
dataset = dataset[dataset['bath'] < dataset['bhk'] + 2]

dataset.drop(['size', 'price_per_sqft'], axis=1, inplace=True)

# 5. One-hot encoding
dummies = pd.get_dummies(dataset['location'])
dataset = pd.concat([dataset, dummies.drop('other', axis=1)], axis=1)
dataset.drop('location', axis=1, inplace=True)

# 6. Prepare Data
X = dataset.drop('price', axis=1)
y = dataset['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=10)

# 7. Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 8. Evaluate
print("R2 Score:", r2_score(y_test, model.predict(X_test)))
print("MAE:", mean_absolute_error(y_test, model.predict(X_test)))

# 9. Cross-Validation
cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
print("Cross-validation score:", cross_val_score(model, X, y, cv=cv))

# 10. Grid Search
def find_best_model(X, y):
    algos = {
        'linear_regression': {
            'model': LinearRegression(),
            'params': {'fit_intercept': [True, False]}
        },
        'lasso': {
            'model': Lasso(),
            'params': {'alpha': [1, 2], 'selection': ['random', 'cyclic']}
        },
        'decision_tree': {
            'model': DecisionTreeRegressor(),
            'params': {'criterion': ['squared_error', 'friedman_mse'], 'splitter': ['best', 'random']}
        }
    }
    scores = []
    for name, config in algos.items():
        gs = GridSearchCV(config['model'], config['params'], cv=cv)
        gs.fit(X, y)
        scores.append({
            'model': name,
            'best_score': gs.best_score_,
            'best_params': gs.best_params_
        })
    return pd.DataFrame(scores, columns=['model', 'best_score', 'best_params'])

print(find_best_model(X, y))

# 11. Prediction Function
def predict_price(location, sqft, bath, bhk):
    loc_index = np.where(X.columns == location)[0]
    x = np.zeros(X.shape[1])
    x[X.columns.get_loc('total_sqft')] = sqft
    x[X.columns.get_loc('bath')] = bath
    x[X.columns.get_loc('bhk')] = bhk
    if len(loc_index) > 0:
        x[loc_index[0]] = 1
    return model.predict([x])[0]

# Example usage
print(predict_price('1st Phase JP Nagar', 1000, 2, 2))
print(predict_price('Indira Nagar', 1000, 3, 3))

# 12. Save Model and Columns
with open('bangalore_home_prices_model.pickle', 'wb') as f:
    pickle.dump(model, f)

columns = {'data_columns': list(X.columns)}
with open("columns.json", "w") as f:
    json.dump(columns, f)
