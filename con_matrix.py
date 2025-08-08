import pandas as pd
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
# Load the confusion matrix from the Excel file

xlsx_file = pd.ExcelFile('/home/system8-user1/TIM-Net_SER-main/TIM-Net_SER-main/Code/Results/RAVDE_10fold_98.96_46_2023-06-18_17-09-07.xlsx')

dataframes = {}

# Iterate over each sheet name in the Excel file
for sheet_name in xlsx_file.sheet_names:
    # Read the sheet into a DataFrame
    df = xlsx_file.parse(sheet_name)
    
    # Store the DataFrame in the dictionary using the sheet name as the key
    dataframes[sheet_name] = df

# Access the DataFrames by sheet name
for sheet_name, df in dataframes.items():
    print(f"Sheet Name: {sheet_name}")
    print(df.iloc[:, 3:])
    print()






# df_confusion = pd.read_excel('/home/system8-user1/TIM-Net_SER-main/TIM-Net_SER-main/Code/Results/RAVDE_10fold_98.96_46_2023-06-18_17-09-07.xlsx')
# print(df_confusion.head(1))
# # Print the confusion matrix
# df_confusion = df_confusion.apply(pd.to_numeric, errors='coerce')

# # Create a heatmap using seaborn
# plt.figure(figsize=(10, 8))
# sns.heatmap(df_confusion, annot=True, cmap='Blues')
# plt.title('Confusion Matrix')
# plt.xlabel('Predicted Labels')            
# plt.ylabel('True Labels')
# plt.show()