# Basic Usage

Once you have your particle images extracted, CLIC can be called using the following command:

### Command 1
```bash
clic-run --dataset /Path/To/PARTICLES/ --num 2000 --model UMAP --comps 3 --gpu --clusters 3
```

In the above example the dataset is provided as a path to the directory where the particle images are stored. If you want to run CLIC on specific files these can be specified as a list of file paths in a `.txt` or `.star` file:

### Command 2
```bash
clic-run --dataset particle_list.txt --num 2000 --model UMAP --comps 3 --gpu --clusters 3
```
### Command 3
```bash
clic-run --dataset particle_list.txt --num 2000 --model UMAP --comps 3 --gpu --clusters 3
```

In all of the above examples the total number of particles considered is 2000. CLIC selects these particles at random from the provided files. Due to algebraic constraints of some of the dimensionality reduction algorithms particle images cannot be resampled. As such the sample number specified by `--num` cannot be greater than the number of available images. If this occurs CLIC will throw a warning and default to the total number of available particles. 

The above examples also have the `--gpu` flag, indicating that GPUs will be utilised if available. If none are available clic will default to using CPUs and notify of this. 

Once you have downloaded the data and unziped it, try running command 1 the ribosome projection data. 

The resultant datafiles are all stored in a subdirectory in the working  directory:

```text
exp_EXPID/
├── batch_0
│   ├── original_space.npy
│   ├── reduced_space.npy
│   ├── disttable.npy
│   ├── large_merges.npy
│   ├── particles_CLIC.star
│   └── particles.star
├── cluster_matrix.npy
├── labels.csv
├── particle_ids.txt
└── times.txt
```
where EXPID is a random alphanumeric 6 character string used to identify experiment performed.

-`particle_ids.txt` contains file information for the particle images.

-`times.txt` contains the run time for each batch and the run time overall.

-`labels.csv` contains the final cluster assignment for each particle image.

-`cluster_matrix.npy` contains the clustering matrix produced for each batch.

As no batching was performed all of the analysis has been stored in the batch_0 directory. When batching is used several other such numbered subdirectories will be produced, depending on batch and dataset size.

Within the `batch_0` subdirectory the files are:

- `original_space.npy` contains the sinogram lines for each of the images before dimensional reduction.

- `reduced_space.npy` contains the sinogram lines for each of the images after dimensional reduction.

-`disttable.npy` contains the distances between sinogram lines, averaged over images. 

-`particles.star` the particle identifiers for each particle randomly selected for the batch. When batching is not used this file is equivalent to `particle_ids.txt`.

-`particles_CLIC.star` Indicates the clusters to which each particle is assigned with each iteration of the cluster flattening algorithm. 

A configuration file for the experiment named `exp_EXPID.json` is also created in a directory named `Configs`.

the models created from the dimensional reductions can also be saved as a `.mod` file by specifying the `--save-model` flag.