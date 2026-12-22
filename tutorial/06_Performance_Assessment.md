# Assessing Clustering Performance


## Collating Configuration information. 

The different configurations for all of the experiments performed can be tabulated in a CSV file using the following command:

### Command 1 

```bash
clic-log-configs
```

The resultant CSV file is labelled as `CWD_config_log.csv` where `CWD` is the current working directory. 

## Collate Classification Accuracy
You can determine and collate classification accuracies using the following command:

### Command 1 
```bash
clic-log-scores
```

Note this works by using file names as ground truth labels. later versions will ask you to provide a defined list of ground truth assignments.