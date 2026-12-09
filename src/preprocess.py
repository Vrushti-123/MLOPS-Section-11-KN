import pandas as pd
import sys
import yaml
import os

## Load parameters from param.yaml

params=yaml.safe_load(open("params.yaml"))['preprocess']
# for accessing the key-value pairs of the "preprocess" parts of the params.yaml file.

def preprocess(input_path,output_path):
    data=pd.read_csv(input_path)
    
    os.makedirs(os.path.dirname(output_path),exist_ok=True) #create a folder (if not already present)
    data.to_csv(output_path,header=None,index=False) # converts data into csv and saves it in the output file.
    print(f"Preprocesses data saved to {output_path}")

if __name__=="__main__":
    preprocess(params["input"],params["output"])
    # from input path to output path (file/data is converted and stored)
    # in this conversion, we have just simply removed the headers/column titles.
    # (check the data.csv files in "raw" and "processed" folders of the "data" folder)
    # we can also more preprocessing if required. also, feature engg and EDA too.
