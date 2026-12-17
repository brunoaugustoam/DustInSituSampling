import numpy as np
import itertools
import os
import pandas as pd
from sklearn.preprocessing import RobustScaler,MinMaxScaler, StandardScaler
from ImageSampler import ImageSampler

def get_element_map(mineral_image,composition_df,element,noise=False,noise_value=0.1):
    # Convert mineral map to element map
    # Create the NumPy Lookup Array
    # The old values (index) must be contiguous integers starting from 0.
    lookup_table = composition_df[element].to_numpy()

    # Convert to element values
    new_matrix = lookup_table[mineral_image]

    # Add  gaussian noise
    if noise:
        new_matrix = new_matrix + new_matrix*np.random.uniform(low=-noise_value, high=noise_value, size=new_matrix.shape)
        new_matrix = np.where(new_matrix<0,0,new_matrix)
    return new_matrix



def run_targeted_sampling(simulation,composition_df,args,targeted_minerals_idx,
                                  max_n_targets_per_mineral,mineral_dict,
                                  element_interest = 'Fe',noise_value=0):

    # Set the seed for the random number generator
    np.random.seed(args['main_seed'])


    # Create an instance of the ImageSampler class
    sampler = ImageSampler(**args)
    args['n_classes']  = args['n_classes']-1

    args['n_spots'] = 1

    # Access the generated image
    image = sampler.main_image 


    croped_composition_all = []
    masked_e_map_all = []

    for n_targets_per_mineral in range(max_n_targets_per_mineral):
        # print(n_targets_per_mineral)

        # Start with empty coords
        selected_coords=[]
        # Loops through selected minerals
        for mineral_id in targeted_minerals_idx: 

            # Get pixel coord where the mineral is present in the image (assumes we have an image class map)
            min_idx = np.where(image==mineral_id)


            ## Call function that activly filters coords within the image
            filtered_coords = sampler.filter_coords(min_idx)
            # get x,y positions
            mineral_coords = (filtered_coords[0],filtered_coords[1])


            #Now we have the coordinates of each mineral in the image
            # We will randomly select #n target spots per mineral
            assert len(mineral_coords[0]) >= n_targets_per_mineral, f"Not enough non-overlapping occurrences of mineral: {mineral_dict[mineral_id]}, to sample {n_targets_per_mineral} targets out of {n_targets_per_mineral} occurrences. Consider reducing n_targets_per_mineral, reduncing void proportion or increasing the image size."
            np.random.seed(args['main_seed']+simulation) 
            random_target_idx = np.random.choice(len(mineral_coords[0]), size=n_targets_per_mineral, replace=False)

            # organize
            random_target_coords_per_mineral = [(mineral_coords[0][i],mineral_coords[1][i]) for i in random_target_idx]
            selected_coords.append(random_target_coords_per_mineral)
        selected_coords = [np.array(item, dtype=int) for sublist in selected_coords for item in sublist]

        seed_set = np.random.randint(0, args['spot_size']*args['spot_size']*(args['spot_size']**2), size=args['spot_size']*args['spot_size']*(args['spot_size']**2))

        mask,coords = sampler.sampling_mask(seed_set=seed_set,
                                        n_spots=args['n_spots'] ,
                                        coords=selected_coords)


        #Same image for every sampling, but the masks change
        e_map = get_element_map(mineral_image=image,composition_df=composition_df,
            element=element_interest,noise=True,noise_value=noise_value) #0.1

        masked_e_map = np.where(mask==1,e_map,0)
        croped_composition = e_map[mask.astype(bool)]

        croped_composition_all.append(croped_composition)
        masked_e_map_all.append(masked_e_map)
    return croped_composition_all, e_map,masked_e_map_all




def get_probabilities(phases_proportion,phases_composition, void_proportion):
    import streamlit as st
    phases_proportion_void = phases_proportion.copy()
    # st.write(phases_proportion.columns)
    p = [phases_proportion[c]/phases_proportion.sum(axis=1).iloc[0] * (100-void_proportion) for c in phases_proportion.columns]
    phases_proportion_void = pd.concat(p,axis=1)
    phases_proportion_void['background'] = void_proportion
    # st.write(phases_proportion_void)



    probs = phases_proportion_void/int(phases_proportion_void.sum(axis=1).iloc[0]) #/sum(phases_proportion_void['phase_proportion'])
    # st.write(probs)
    probs = probs.loc['phase_proportion'].to_list()
    # st.write(probs)

    probs = [round(p,6) for p in probs]
    # st.write(probs)

    phases_composition_void = phases_composition.copy()
    phases_composition_void.loc[:,'phase_proportion'] =probs
    # st.write(probs)
    # st.write('end ')


    return phases_proportion_void,phases_composition_void,probs


def scaler(df,standarization=False,minmax=False):
    if standarization:
        # Create a StandardScaler object
        scaler = StandardScaler()
        # Fit and transform the data
    else:
        # Create a RobustScaler object
        scaler = RobustScaler(quantile_range=(5, 95))
        # Fit and transform the data
    df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)
        
    if minmax:
        # Create a MinMaxScaler object
        scaler = MinMaxScaler()
        # Fit and transform the data
    df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

    return df


def pre_process_for_pca(data,targeted_minerals,n_targets_per_mineral,standarization = False ,minmax = True ):
    
    # Normalize data
    norm_data = scaler(data,standarization=standarization,minmax=minmax)
    
    targeted_spots = []

    for mineral in targeted_minerals:
        targeted_spots  = targeted_spots + [mineral]*n_targets_per_mineral

    #make a list of 'random' assign to fill the list to match the number of spots
    if len(targeted_spots) < data.shape[0]: #n_spots:
        non_targeted_spots = ['random'] * (int(norm_data.shape[0]) - len(targeted_spots))
        targeted_spots = targeted_spots + non_targeted_spots

    return norm_data, targeted_spots


def load_standard_composition(parent_folder, filename = 'monte-carlo3_composition.csv'):
    # phases_composition is the composition of each phase in the sample - represents the bulk chemical compisition of each phase
    # SiO2 in %wt, Ti, Ni, and Ce in ppm
    phases_composition = pd.read_csv(os.path.join(parent_folder,filename), sep=';') #get_phase_composition_multi()
    # phases_composition.drop('phase_composition', axis=1, inplace=True)



    # phases_proportion is the amount of each phase in the entire sample - represents the amout detect in a segmentation or manual classification
    phases_proportion = phases_composition[['mineral','phase_proportion']] # {'phase1' : 54, 'phase2' : 25, 'phase3' : 14,   'phase4' : 6.4, 'phase5' : 0.5, 'phase6' : 0.1}
    phases_proportion = phases_proportion.set_index('mineral').T
    # phases_proportion_sum = np.sum(phases_proportion,axis=1)


    # Mineral phases
    # mineral_phases = phases_composition['mineral'].unique()



    # # Lets obtain the mean sample compostion give all the phases and their contributions
    elements_analyzed = phases_composition.columns[2:]
    sample_mean_composition = {}
    for oxide in elements_analyzed:
        # sample_mean_composition[oxide] = np.round(sum([phases_composition.query('mineral == @phase')['phase_proportion'] *phases_composition.query('mineral == @phase')[oxide] for phase in mineral_phases]) / sum(phases_composition['phase_proportion']),2)
        sample_mean_composition[oxide] = np.round(np.sum(phases_composition['phase_proportion']*phases_composition[oxide])/np.sum(phases_composition['phase_proportion']),2)
    sample_mean_composition= pd.DataFrame(sample_mean_composition, index=[0])
    return phases_composition,phases_proportion,elements_analyzed,sample_mean_composition


# ----------------------------------------------------------------
# ----------------------------------------------------------------
def image_composition(img,elements_analyzed,composition):
    unique,counts = np.unique(img, return_counts=True)

    raw_df = pd.DataFrame({'mineral':u,'count':c} for u,c in zip(unique,counts))

    raw_df = raw_df[raw_df['mineral'] !=  'background'] #raw_df.index[-1]]

    # composition = composition[composition['mineral'] != 'background']

    raw_df['percentage'] = raw_df['count']/sum(raw_df['count'])*100

    # import streamlit as st
    # st.dataframe(composition)
    # st.dataframe(raw_df)

    raw_df = raw_df.merge(composition, left_on=raw_df.index, right_index=True)
    composition_df = raw_df.loc[:,elements_analyzed]
    composition_df = composition_df * raw_df['percentage'].values.reshape(-1,1) / 100
    return composition_df, raw_df, unique,counts


def get_mineral_count(simulation_number,df_sampled, unique_sampled, n_classes):
    
    minerals_count_in_subset = pd.DataFrame(index=[simulation_number], columns=np.arange(0,n_classes))
    minerals_proportion_in_subset = pd.DataFrame(index=[simulation_number], columns=np.arange(0,n_classes))

    # minerals_count_in_subset.loc[simulation_number, unique_sampled] = df_sampled['count'] #counts/n_spots*100
    minerals_count_in_subset.loc[simulation_number, df_sampled.index] = df_sampled['count']
    minerals_proportion_in_subset.loc[simulation_number, unique_sampled] = df_sampled['percentage'] #counts
    for phase in np.arange(0,n_classes):
        if phase not in unique_sampled:
            # df_sampled.loc[phase,'count'] = 0
            minerals_count_in_subset.loc[simulation_number,phase] = 0
            minerals_proportion_in_subset.loc[simulation_number,phase] = 0

    return minerals_count_in_subset, minerals_proportion_in_subset




# ----------------------------------------------------------------
# Since standardzing or minmax scaling is not adequated for compositional data, let's implement some auxiliary functions, such as Centered Log-Ratio (CLR) Transformation 
# ----------------------------------------------------------------

"""Concept:
Divides each component of the composition by the geometric mean of all components.
Then takes the natural logarithm of the ratios.

Formula:
Let x_i be the i-th component of the composition.
g(x) is the geometric mean: g(x) = (x_1 * x_2 * ... * x_D)^(1/D) where D is the number of components.
CLR(x_i) = log(x_i / g(x))

Key Features:
Symmetric: Treats all components equally.
Interpretable: Relates each component to the overall average of the composition.
"""


def clr_transformation(df,ppm_columns=None):
    """
    Performs the Centered Log-Ratio (CLR) transformation on a compositional dataset.

    Args:

    This approach leverages the property that the mean of the logarithms of a set of numbers 
    is equal to the logarithm of their geometric mean.
    """
    # Check for zero or negative values
    if (df <= 0).any(axis=None):
        df.replace(0, 1e-15, inplace=True)
        import warnings
        warnings.warn("CLR transformation cannot be applied to data with zero or negative values."
                      "Zero was converted to 1e-15 to avoid undefined results.")

    # Convert DataFrame to longdouble for higher precision
    df_clr = df.astype(np.longdouble) 

    # Calculate the geometric mean of each row
    g = np.exp(np.mean(np.log(df), axis=1))
    g_series = pd.Series(g, index=df.index) # Create a series for faster division
    # Divide each component by the geometric mean and take the natural logarithm
    df_clr = df_clr.div(g_series, axis=0) # Divide each component by the geometric mean 

    
    df_clr = np.log(df_clr)

    return df_clr

def ppm_to_wt(df,ppm_columns=None):

    if ppm_columns == None:
        ppm_columns = ['Ni', 'Ce', 'Sr', 'Ba', 'Y', 'La', 'Cu', 'Cr', 'Sc',
       'Zn', 'Mo', 'Pb', 'Co', 'Li']
    df[ppm_columns] = df[ppm_columns] / 10000
    return df
    

import pandas as pd

def closure_data(df, target_sum=100):
  """
  Rescales each row of a DataFrame so that the sum of values in each row equals the target_sum.

  Args:
      df: pandas DataFrame containing the data.
      target_sum: The desired sum for each row (default: 100).

  Returns:
      pandas DataFrame with rescaled values.
  """

  # Calculate the sum of each row
  row_sums = df.sum(axis=1)

  # Rescale each row by dividing by the row sum and multiplying by the target_sum
  df_rescaled = df.div(row_sums, axis=0) * target_sum

  return df_rescaled




import math
def calculate_log_scale_widths(positions, original_position, original_width):
    """
    Calculates widths for boxplots at different positions on a log scale,
    maintaining visual consistency with an original boxplot.

    Args:
        positions: A list of positions for the boxplots.
        original_position: The position of the original boxplot.
        original_width: The width of the original boxplot.

    Returns:
        A list of widths corresponding to the input positions.
    """

    original_high = original_position + original_width
    log_original_position = math.log10(original_position)
    log_original_high = math.log10(original_high)
    log_width = log_original_high - log_original_position

    widths = []
    for new_position in positions:
        log_new_position = math.log10(new_position)
        log_new_high = log_new_position + log_width
        new_high = 10**log_new_high
        new_width = new_high - new_position
        widths.append(new_width)

    return widths


#### Get highest absolute loadings 
def get_top_two_abs_elements_list(df: pd.DataFrame) -> dict:
    """
    Identifies the two elements with the highest absolute values for each
    principal component (PC) and returns them as a dictionary of lists.

    Args:
        df: A pandas DataFrame where rows represent principal components (e.g., PC1, PC2)
            and columns represent elements with numerical values.

    Returns:
        A dictionary where keys are PC names and values are lists containing the
        names of the two elements with the highest absolute values (in descending order).
    """
    top_elements_list = {}
    for index, row in df.iterrows():
        # Calculate the absolute values of the row
        abs_row = row.abs()
        # Sort the absolute values in descending order
        sorted_abs_row = abs_row.sort_values(ascending=False)
        # Get the names of the top two elements based on absolute values
        top1 = sorted_abs_row.index[0]
        top2 = sorted_abs_row.index[1]
        # top3 = sorted_abs_row.index[3]
        top_elements_list[index] = [top1, top2]

    return top_elements_list



#### Get highest absolute loadings
def get_top_three_abs_elements_list(df: pd.DataFrame) -> dict:
    """
    Identifies the two elements with the highest absolute values for each
    principal component (PC) and returns them as a dictionary of lists.

    Args:
        df: A pandas DataFrame where rows represent principal components (e.g., PC1, PC2)
            and columns represent elements with numerical values.

    Returns:
        A dictionary where keys are PC names and values are lists containing the
        names of the two elements with the highest absolute values (in descending order).
    """
    top_elements_list = {}
    for index, row in df.iterrows():
        # Calculate the absolute values of the row
        abs_row = row.abs()
        # Sort the absolute values in descending order
        sorted_abs_row = abs_row.sort_values(ascending=False)
        # Get the names of the top two elements based on absolute values
        top1 = sorted_abs_row.index[0]
        top2 = sorted_abs_row.index[1]
        top3 = sorted_abs_row.index[2]
        top_elements_list[index] = [top1, top2,top3]

    return top_elements_list


from sklearn.decomposition import PCA

def get_pca_data(norm_data, n_components, targets):

    mask = ~norm_data.isna().any(axis=1)

    norm_data = norm_data[mask]
    targets   = np.asarray(targets)[mask.values]   

    pca = PCA(n_components=n_components).fit(norm_data)

    comps = pca.transform(norm_data)

    per_var = np.round(pca.explained_variance_ratio_ * 100, 1)
    labels = [f'PC{i}' for i in range(1, len(per_var)+1)]

    components = pd.DataFrame(
        comps,
        index=norm_data.index,
        columns=labels
    )

    components["target"] = targets

    loadings_df = pd.DataFrame(
        pca.components_,
        columns=norm_data.columns,
        index=labels
    )

    return pca, components, loadings_df, per_var






