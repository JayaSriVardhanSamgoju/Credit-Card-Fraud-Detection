import kagglehub
import os
import shutil

print("Downloading dataset...")
path = kagglehub.dataset_download('mlg-ulb/creditcardfraud')
print("Downloaded to:", path)

target_dir = os.path.join(os.getcwd(), 'data')
os.makedirs(target_dir, exist_ok=True)

# Find the csv file in the downloaded path
csv_file = None
for root, dirs, files in os.walk(path):
    for file in files:
        if file.endswith('.csv'):
            csv_file = os.path.join(root, file)
            break

if csv_file:
    print(f"Found CSV at: {csv_file}")
    target_file = os.path.join(target_dir, 'creditcard.csv')
    print(f"Copying to: {target_file}")
    shutil.copy2(csv_file, target_file)
    print("Copy complete!")
else:
    print("Could not find a .csv file in the downloaded dataset.")
