import splitfolders

input_folder = "data/processed_data"
output_folder = "data/split_data"

# 70% Train, 15% Val, 15% Test
splitfolders.ratio(input_folder,output=output_folder, seed=1337, ratio=(.7, .15, .15))