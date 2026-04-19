
# # %% Cross validation Pipeline
# from sklearn.pipeline import Pipeline

# for model in models_list:
#     #ipeline = Pipeline([
#         ("scaler", StandardScaler()),
#         "model", model)
#     ])

#     scores = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")

#     print(f"\n{model.__class__.__name__}")
#     print("F1 per fold:", np.round(scores, 4))
#     print("Mean F1:", round(scores.mean(), 4))