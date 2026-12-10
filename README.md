# QEC-MLP-Code-for-paper

The project was conducted on Google Sycamore's dataset. The dataset can be accessed through this link: https://zenodo.org/records/11403595. google_sycamore_surface_code_d3_d5.zip was utilized for this paper. 

The two decoder scripts available are for: MWPM uncorrelated and FNN. Both scripts can be modified to be executed on the dataset path in another system. 

Description of decoders

MWPM uncorrelated is a version of the MWPM algorithm which assumes that the errors caused by X and Z physical errors are uncorrelated to each other, thus It does not map Y errors. This is the baseline performance algorithm used as any gains that arise from FNN can be attributed to its ability to map and model correlated errors. It's implemented using pymatching.

The FNN model is implemented using PyTorch. The model has an input feature length of 1024 using zero padding. The model has 1128 neurons in total, distributed across 3 layers(720--> 256--> 128). The model is trained on detection_events.b8 with actual_observable as the target.

The data for actual_observable can retrieved from the parquet files in the dataset folder.
