import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
import yaml
import os
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URI']="https://dagshub.com/vrushtip2006/MLOPS-Section-11-KN.mlflow"
os.environ['MLFLOW_TRACKING_USERNAME']="vrushtip2006"
os.environ["MLFLOW_TRACKING_PASSWORD"]="e105cd99960fe301d5a6173c458d82c7c61f8bda"


# Load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data=pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data["Outcome"]

    mlflow.set_tracking_uri("https://dagshub.com/vrushtip2006/MLOPS-Section-11-KN.mlflow")

    ## load the model from the disk, use the already tarined model :)
    model=pickle.load(open(model_path,'rb'))

    predictions=model.predict(X)
    accuracy=accuracy_score(y,predictions)
    ## log metrics to MLFLOW

    mlflow.log_metric("accuracy",accuracy)
    print("Model accuracy:{accuracy}")

if __name__=="__main__":
    evaluate(params["data"],params["model"])
