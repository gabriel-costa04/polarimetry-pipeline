#### by: Gabriel Silva Costa #######################
# Run this code with the command 'python plot_stokes.py' in your terminal
# This code plots all the stokes parameters and 1d cuts
# Remember of insert the path correctly where indicated


############# Setting section #################################

#Define the path to the mueller columns file you want to plot
path0 = "/home/gcosta/fisica/bingo_freq/bingo_freq/" #Path to your files
jobName = ["bf40-x-n512-r05","bf40-y-n512-r05","bf40-45-n512-r05","bf40-_45-n512-r05","bf40-rhc-n512-r05","bf40-lhc-n512-r05"] #Names of your files
path1 = '/spherical_grid.grd' #End of your files

#Inform configurations of grasp. This should be the same range that you set up in grasp.
uv_max = 0.05
uv_min = -0.05
#Define the desired area for plot (for as larger as possible write 'None'):
dec_max = None #-4 #-6.5
dec_min = None #-26 #-28.5
ra_max = None #11
ra_min = None #-11
#Define dB scale (for as larger as possible select 'None'):
I_min = None #-40.
I_max = None #52.
V_min = None #-30.
V_max = None #30.

#Define the frequency index you want to plot (0 to 7). The frequencies are [980 , 1020 , 1060 , 1100 , 1140 , 1180 , 1220 , 1260 ] MHz
freq_index = 4
frequencies = [980 , 1020 , 1060 , 1100 , 1140 , 1180 , 1220 , 1260 ]

#Define if you want to save the mueller matrix in .grd files
normalization = False #If True, the mueller matrix will be normalized by the maximum of each stokes parameter
save_mm_grd = False

#Define if you want to save the figure
save_mm_fig = True
path_mm_fig = "/home/gcosta/fisica/bingo_freq/bingo_freq/" #Path to save the figure

import numpy as np
import matplotlib.pyplot as plt
import os
import scipy.interpolate as interpolate
deg = 180./np.pi

def remove_spaces(line):
    line = line.split(" ")
    while True:
        try: line.remove("")
        except: break
    return line

def grasp_spher_grd_file(filename, shift_center=True, verbose=False):
	if verbose: print("\nCollecting data from {}".format(filename))

	grd_file = open(filename,"r")
	# Going over the headers

	for line in grd_file:
		# Only considers the last registered frequency.
		if "FREQUENCY:" in line: freqs = remove_spaces(line)
		if line=="++++\n": break
	grd_file.readline()

	freqs = np.array([float(freqs[i]) for i in range(len(freqs)) if i%2==1 and i!=0])

	# NSET:  number of field sets or beams.
	# ICOMP: denotes field components. If NCOMP = 3, linear co and cx components are given.
	# NCOMP: number of components. If NCOMP = 2, two field components for each point are given.
	# IGRID: control parameter of field grid type. If IGRID = 1, grid is uv type.
	config = remove_spaces(grd_file.readline())
	nset = int(config[0])
	if config[1:4] != ["3","2","1\n"]:
		if input("Different configurations found (NSET, ICOMP, NCOMP and/or IGRID). Are you sure you want to continue? (y/n)") != "y":
			print("Stopping execution")
			return False # arrumar esse return lá embaixo


	grid_center = [[]]*nset

	if not shift_center:

		for f in range(nset):
			grid_center[f] = remove_spaces(grd_file.readline())
			for i in range(2): grid_center[f][i] = float(grid_center[f][i])

	else:

		for f in range(nset): grd_file.readline()


	grid_lim = []
	Npoints = []
	data = []

	for f in range(nset):

		line = remove_spaces(grd_file.readline())
		grid_lim.append([])
		for i in range(4): grid_lim[f].append(float(line[i]))

		# Getting the number of points

		line = remove_spaces(grd_file.readline())
		Npoints.append([int(line[0]), int(line[1])])


		# Getting data

		data.append([])

		for i in range(Npoints[f][0]*Npoints[f][1]):

			line = remove_spaces(grd_file.readline())
			data[f].append([float(comp) for comp in line])

			if i==Npoints[f][0]*Npoints[f][1]: print(data[f][i])

		if shift_center:

			co_real = np.array(data)[f][:,0] # Real co
			co_imag = np.array(data)[f][:,1] # Imag co
			co_2 = co_real**2 + co_imag**2

			max_point = np.where(co_2==max(co_2))[0][0]    # Selects the first maximum found
			grid_center[f] = [0,0]

			grid_center[f][0] = grid_lim[f][0] + (max_point%Npoints[f][0])*(grid_lim[f][2]-grid_lim[f][0])/(Npoints[f][0]-1)
			grid_center[f][1] = grid_lim[f][1] + (max_point//Npoints[f][1])*(grid_lim[f][3]-grid_lim[f][1])/(Npoints[f][1]-1)


	return np.array(data), np.array(grid_lim), np.array(grid_center), np.array(Npoints), np.array(freqs)

def peak ( P ):
    import numpy as np
    pn = int( np.sqrt (len(P) ) )
    peak = max(P)
    P =np.reshape( P , (pn,pn) , order = 'F' )
    for i in range(pn):
        for j in range(pn):
            if( P[i,j] == peak ):
                i_peak = i
                j_peak = j
    return i_peak, j_peak


def uv2radec( uv_min, uv_max, pn, delta  ):
    deg = 180./np.pi
    delta = delta/deg
    #Define uv arrays
    uv = np.linspace( uv_min, uv_max, pn )
    uv_min = min(uv)
    uv_max = max(uv)
    u = np.ones( (pn,pn) )
    v = np.ones( (pn,pn) )
    for i in range(pn):
        u[:,i] = uv[i]
        v[i,:] = uv[i]
    u = np.reshape( u, pn**2  )
    v = np.reshape( v, pn**2  )
    #Define cartesian
    x = u
    y = v
    z = np.sqrt( 1. - u**2 - v**2 )
    #Define rotation
    x_new = np.cos(delta)*x + np.sin(delta)*z
    y_new = y
    z_new = -np.sin(delta)*x + np.cos(delta)*z
    #Define ra, dec
    dec = np.arcsin(z_new)*deg
    ra = np.arctan2( y_new, x_new)*deg
    return ra, dec

def Stokes(dados):
    #The linear components squared
    linear_co = dados[:,0]**2 + dados[:,1]**2
    linear_cx = dados[:,2]**2 + dados[:,3]**2
    #The linear components squared ( 45 degrees rotated basis )
    linear_a = 0.5*(  ( dados[:,0] + dados[:,2]  )**2  + ( dados[:,1] + dados[:,3]  )**2   )
    linear_b = 0.5*(  ( -dados[:,0] + dados[:,2]  )**2  + ( -dados[:,1] + dados[:,3]  )**2   )
    #The circular components squared
    circular_rhc = 0.5*( ( dados[:,0] + dados[:,3] )**2 + (  dados[:,1] - dados[:,2]  )**2 )
    circular_lhc = 0.5*( ( dados[:,0] - dados[:,3] )**2 + (  dados[:,1] + dados[:,2]  )**2 )
    # Stokes parameters
    stokes_I = linear_co + linear_cx
    stokes_Q = linear_co - linear_cx
    stokes_U = linear_a - linear_b
    stokes_V = circular_rhc - circular_lhc

    return np.array([stokes_I,stokes_Q,stokes_U,stokes_V]).T

def salva_comp_mueller(data, comp, path = "/home/gcosta/fisica/bingo_freq/mueller/"):
    # Exemplo de array com floats
    array = np.array([data,np.zeros(len(m11)),np.zeros(len(m11)),np.zeros(len(m11))]).T  # Substitua com seu array
    path_mueller = path + comp + "/"

# Cabeçalho
    header = """
VERSION: TICRA-EM-FIELD-V0.1
Field data in grid
SOURCE_FIELD_NAME: dual_main_po
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  1.1000 GHz,
SOURCE_FIELD_NAME: dual_feed_02
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  1.1000 GHz,
SOURCE_FIELD_NAME: dual_sub_po
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  1.1000 GHz,
++++
1
        1           3           2           1
        0           0
-0.5000000000E-01 -0.5000000000E-01  0.5000000000E-01  0.5000000000E-01
        516         516           0
"""

    # Salvando o cabeçalho e o array no arquivo 'dados.txt'
    directory = os.path.dirname(path_mueller)

        # Criar o diretório, se não existir
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path_mueller + 'spherical_grid.grd', 'w') as file:
        file.write(header)  # Escreve o cabeçalho
        np.savetxt(file, array, fmt='%.18g')  # Salva o array com precisão total de float64

def salva_comp_mueller_freq(data, comp, path = "/home/gcosta/fisica/bingo_freq/mueller/"):
    """
    Save Mueller matrix components for multiple frequencies in a single file.

    Parameters:
    data (list): List of numpy arrays, each representing data for a different frequency
    comp (str): Component name (e.g., 'm11', 'm12', etc.)
    """
    path_mueller = path + comp + "/"

    # Create the directory if it doesn't exist
    directory = os.path.dirname(path_mueller)
    if directory:
        os.makedirs(directory, exist_ok=True)

    # Header for the file
    header = """
VERSION: TICRA-EM-FIELD-V0.1
Field data in grid
SOURCE_FIELD_NAME: dual_main_po
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  0.9800 GHz, 1.0200 GHz, 1.0600 GHz, 1.1000 GHz, 1.1400 GHz, 1.1800 GHz, 1.2200 GHz, 1.2600 GHz,
SOURCE_FIELD_NAME: dual_feed_02
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  0.9800 GHz, 1.0200 GHz, 1.0600 GHz, 1.1000 GHz, 1.1400 GHz, 1.1800 GHz, 1.2200 GHz, 1.2600 GHz,
SOURCE_FIELD_NAME: dual_sub_po
FREQUENCY_NAME: dual_frequencies
FREQUENCY:  0.9800 GHz, 1.0200 GHz, 1.0600 GHz, 1.1000 GHz, 1.1400 GHz, 1.1800 GHz, 1.2200 GHz, 1.2600 GHz,
++++
 1
           8           3           2           1
           0           0
           0           0
           0           0
           0           0
           0           0
           0           0
           0           0
           0           0
 -0.5000000000E-01 -0.5000000000E-01  0.5000000000E-01  0.5000000000E-01
         512         512           0
"""

    with open(path_mueller + 'spherical_grid.grd', 'w') as file:
        file.write(header)

        # Write each frequency's data, separated by the requested separator
        for i, freq_data in enumerate(data):
            # For each frequency, create a 4-column array (with zeros in cols 2-4)
            formatted_data = np.array([freq_data,
                                      np.zeros(len(freq_data)),
                                      np.zeros(len(freq_data)),
                                      np.zeros(len(freq_data))]).T

            # Save the formatted data for this frequency
            np.savetxt(file, formatted_data, fmt='%.18g')

            # Add separator between frequencies (except after the last one)
            if i < len(data) - 1:
                file.write(" -0.5000000000E-01 -0.5000000000E-01  0.5000000000E-01  0.5000000000E-01\n         512         512           0\n")

def Stokes_radec(stokes):
    #Interpolate to radec coordinates
    I_radec = interpolate.griddata( (ra, dec), stokes[:,0], (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
    Q_radec = interpolate.griddata( (ra, dec), stokes[:,1], (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
    U_radec = interpolate.griddata( (ra, dec), stokes[:,2], (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
    V_radec = interpolate.griddata( (ra, dec), stokes[:,3], (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
    return np.array([I_radec,Q_radec,U_radec,V_radec])

pathX = grasp_spher_grd_file(path0 + jobName[0] + path1, shift_center=True, verbose=True)[0]
pathY = grasp_spher_grd_file(path0 + jobName[1] + path1, shift_center=True, verbose=True)[0]
path45 = grasp_spher_grd_file(path0 + jobName[2] + path1, shift_center=True, verbose=True)[0]
path_45 = grasp_spher_grd_file(path0 + jobName[3] + path1, shift_center=True, verbose=True)[0]
pathRHC = grasp_spher_grd_file(path0 + jobName[4] + path1, shift_center=True, verbose=True)[0]
pathLHC = grasp_spher_grd_file(path0 + jobName[5] + path1, shift_center=True, verbose=True)[0]

nbeams = 8
dataX = [pathX[indice] for indice in range(nbeams)]
dataY = [pathY[indice] for indice in range(nbeams)]
data45 = [path45[indice] for indice in range(nbeams)]
data_45 = [path_45[indice] for indice in range(nbeams)]
dataRHC = [pathRHC[indice] for indice in range(nbeams)]
dataLHC = [pathLHC[indice] for indice in range(nbeams)]

stokesX = np.array([Stokes(beam) for beam in dataX])
stokesY = np.array([Stokes(beam) for beam in dataY])
stokes45 = np.array([Stokes(beam) for beam in data45])
stokes_45 = np.array([Stokes(beam) for beam in data_45])
stokesRHC = np.array([Stokes(beam) for beam in dataRHC])
stokesLHC = np.array([Stokes(beam) for beam in dataLHC])

S1 = 0.5*(stokesX+stokesY)
S2 = 0.5*(stokesX-stokesY)
S3 = 0.5*(stokes45-stokes_45)
S4 = 0.5*(stokesLHC-stokesRHC)

if save_mm_grd:
    #normalization
    if normalization:
        S1 = np.array( [S1[freq,:,:]/S1[freq,:,0].max() for freq in range(len(S1[:,0,0]))] )
        S2 = np.array( [S2[freq,:,:]/S2[freq,:,1].max() for freq in range(len(S2[:,0,1]))] )
        S3 = np.array( [S3[freq,:,:]/S3[freq,:,2].max() for freq in range(len(S3[:,0,2]))] )
        S4 = np.array( [S4[freq,:,:]/S4[freq,:,3].max() for freq in range(len(S4[:,0,3]))] )

    m11 = S1[:,:,0]
    m21 = S1[:,:,1]
    m31 = S1[:,:,2]
    m41 = S1[:,:,3]

    m12 = S2[:,:,0]
    m22 = S2[:,:,1]
    m32 = S2[:,:,2]
    m42 = S2[:,:,3]

    m13 = S3[:,:,0]
    m23 = S3[:,:,1]
    m33 = S3[:,:,2]
    m43 = S3[:,:,3]

    m14 = S4[:,:,0]
    m24 = S4[:,:,1]
    m34 = S4[:,:,2]
    m44 = S4[:,:,3]

    dados = [[m11,"m11"],[m12,"m12"],[m13,"m13"],[m14,"m14"],
            [m21,"m21"],[m22,"m22"],[m23,"m23"],[m24,"m24"],
            [m31,"m31"],[m32,"m32"],[m33,"m33"],[m34,"m34"],
            [m41,"m41"],[m42,"m42"],[m43,"m43"],[m44,"m44"]]

    for mueller_data in dados:
        salva_comp_mueller_freq(mueller_data[0],mueller_data[1])

#Normalization
I_I_0 = max( S1[freq_index,:,0] )
Q_I_0 = max( S2[freq_index,:,1] )
U_I_0 = max( S3[freq_index,:,2] )
V_I_0 = max( S4[freq_index,:,3] )

data_I = S1[freq_index,:,:]/(I_I_0)
data_Q = S2[freq_index,:,:]/(Q_I_0)
data_U = S3[freq_index,:,:]/(U_I_0)
data_V = S4[freq_index,:,:]/(V_I_0)

#Mueller matrix rows ()
S_I_prime = np.array([data_I[:,0],data_Q[:,0],data_U[:,0],data_V[:,0]])
S_Q_prime = np.array([data_I[:,1],data_Q[:,1],data_U[:,1],data_V[:,1]])
S_U_prime = np.array([data_I[:,2],data_Q[:,2],data_U[:,2],data_V[:,2]])
S_V_prime = np.array([data_I[:,3],data_Q[:,3],data_U[:,3],data_V[:,3]])
pn = int(np.sqrt(len(S_I_prime[0])))

# Define the grid for interpolation
ra, dec = uv2radec( uv_min, uv_max, pn, 105. )
ra_min = ra_min or min(ra)
ra_max = ra_max or max(ra)
dec_min = dec_min or min(dec)
dec_max = dec_max or max(dec)
dec_i = np.linspace(dec_min, dec_max, pn)
ra_i = np.linspace(ra_min, ra_max, pn)

#Interpolate to radec coordinates
S_I_prime_radec = interpolate.griddata( (ra, dec), S_I_prime.T, (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
S_Q_prime_radec = interpolate.griddata( (ra, dec), S_Q_prime.T, (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
S_U_prime_radec = interpolate.griddata( (ra, dec), S_U_prime.T, (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )
S_V_prime_radec = interpolate.griddata( (ra, dec), S_V_prime.T, (ra_i[None,:], dec_i[:,None]), method='linear',  fill_value =  0. )

#Transform to dB
S_I_prime_radec_db = -1*np.ones(S_I_prime_radec.shape)
S_I_prime_radec_db_minus = -1*np.ones(S_I_prime_radec.shape)
S_Q_prime_radec_db = np.zeros(S_I_prime_radec.shape)
S_Q_prime_radec_db_minus = -1*np.ones(S_I_prime_radec.shape)
S_U_prime_radec_db = -1*np.ones(S_I_prime_radec.shape)
S_U_prime_radec_db_minus = -1*np.ones(S_I_prime_radec.shape)
S_V_prime_radec_db = -1*np.ones(S_I_prime_radec.shape)
S_V_prime_radec_db_minus = -1*np.ones(S_I_prime_radec.shape)

ind_lower_I = np.where(S_I_prime_radec < 0)
coord_lower_I = np.array([ind_lower_I[0], ind_lower_I[1], ind_lower_I[2]])
ind_major_I = np.where(S_I_prime_radec >= 0)
coord_major_I = np.array([ind_major_I[0], ind_major_I[1], ind_major_I[2]])

ind_lower_Q = np.where(S_I_prime_radec < 0)
coord_lower_Q = np.array([ind_lower_Q[0], ind_lower_Q[1], ind_lower_Q[2]])
ind_major_Q = np.where(S_I_prime_radec >= 0)
coord_major_Q = np.array([ind_major_Q[0], ind_major_Q[1], ind_major_Q[2]])

ind_lower_U = np.where(S_I_prime_radec < 0)
coord_lower_U = np.array([ind_lower_U[0], ind_lower_U[1], ind_lower_U[2]])
ind_major_U = np.where(S_I_prime_radec >= 0)
coord_major_U = np.array([ind_major_U[0], ind_major_U[1], ind_major_U[2]])

ind_lower_V = np.where(S_I_prime_radec < 0)
coord_lower_V = np.array([ind_lower_V[0], ind_lower_V[1], ind_lower_V[2]])
ind_major_V = np.where(S_I_prime_radec >= 0)
coord_major_V = np.array([ind_major_V[0], ind_major_V[1], ind_major_V[2]])

S_I_prime_radec_db[coord_major_I.T[:,0],coord_major_I.T[:,1],coord_major_I.T[:,2]] = 10*np.log10( S_I_prime_radec[coord_major_I.T[:,0],coord_major_I.T[:,1],coord_major_I.T[:,2]]  )
S_I_prime_radec_db_minus[coord_lower_I.T[:,0],coord_lower_I.T[:,1],coord_lower_I.T[:,2]] = 10*np.log10( -S_I_prime_radec[coord_lower_I.T[:,0],coord_lower_I.T[:,1],coord_lower_I.T[:,2]]  )
S_Q_prime_radec_db[coord_major_Q.T[:,0],coord_major_Q.T[:,1],coord_major_Q.T[:,2]] = 10*np.log10( S_Q_prime_radec[coord_major_Q.T[:,0],coord_major_Q.T[:,1],coord_major_Q.T[:,2]]  )
S_Q_prime_radec_db_minus[coord_lower_Q.T[:,0],coord_lower_Q.T[:,1],coord_lower_Q.T[:,2]] = 10*np.log10( -S_Q_prime_radec[coord_lower_Q.T[:,0],coord_lower_Q.T[:,1],coord_lower_Q.T[:,2]]  )
S_U_prime_radec_db[coord_major_U.T[:,0],coord_major_U.T[:,1],coord_major_U.T[:,2]] = 10*np.log10( S_U_prime_radec[coord_major_U.T[:,0],coord_major_U.T[:,1],coord_major_U.T[:,2]]  )
S_U_prime_radec_db_minus[coord_lower_U.T[:,0],coord_lower_U.T[:,1],coord_lower_U.T[:,2]] = 10*np.log10( -S_U_prime_radec[coord_lower_U.T[:,0],coord_lower_U.T[:,1],coord_lower_U.T[:,2]]  )
S_V_prime_radec_db[coord_major_V.T[:,0],coord_major_V.T[:,1],coord_major_V.T[:,2]] = 10*np.log10( S_V_prime_radec[coord_major_V.T[:,0],coord_major_V.T[:,1],coord_major_V.T[:,2]]  )
S_V_prime_radec_db_minus[coord_lower_V.T[:,0],coord_lower_V.T[:,1],coord_lower_V.T[:,2]] = 10*np.log10( -S_V_prime_radec[coord_lower_V.T[:,0],coord_lower_V.T[:,1],coord_lower_V.T[:,2]]  )

S_I_prime_radec_db = 10*np.log10( S_I_prime_radec  )
S_I_prime_radec_db_minus = 10*np.log10( -S_I_prime_radec  )
S_Q_prime_radec_db = 10*np.log10( S_Q_prime_radec  )
S_Q_prime_radec_db_minus = 10*np.log10( -S_Q_prime_radec  )
S_U_prime_radec_db = 10*np.log10( S_U_prime_radec  )
S_U_prime_radec_db_minus = 10*np.log10( -S_U_prime_radec  )
S_V_prime_radec_db = 10*np.log10( S_V_prime_radec  )
S_V_prime_radec_db_minus = 10*np.log10( -S_V_prime_radec  )

#Define color scale
I_max1 = 10*np.log10( max( np.reshape( abs(data_I.T[0]), pn**2) ) )
I_min1 = 10*np.log10( min( np.reshape(abs(data_I.T[0]), pn**2) ) )
V_max1 = 10*np.log10( max( np.reshape( abs(data_V.T[3]), pn**2) ) )
V_min1 = 10*np.log10( min( np.reshape(abs(data_V.T[3]), pn**2) ) )
I_max = I_max or I_max1
I_min = I_min or I_min1
V_max = V_max or V_max1
V_min = V_min or V_min1

# Criando o grid de subplots
fig = plt.figure(figsize=[8, 8])
gs = fig.add_gridspec(4, 4, hspace=0, wspace=0)
(ax11, ax12, ax13, ax14), (ax21, ax22, ax23, ax24), (ax31, ax32, ax33, ax34), (ax41, ax42, ax43, ax44) = gs.subplots(sharex='col', sharey='row')

# Título geral com espaçamento ajustado
fig.suptitle(rf'BINGO Mueller Matrix (f={frequencies[freq_index]}MHz)', fontsize=16, y=0.96)  # Ajuste de y para afastar o título dos subplots

# Inicializando a lista para armazenar as imagens
im = []

# # Títulos das colunas
ax11.set_title('I')
ax12.set_title('Q')
ax13.set_title('U')
ax14.set_title('V')

# Column 1
im.append(ax11.imshow(S_I_prime_radec_db_minus[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))
im.append(ax11.imshow(S_I_prime_radec_db[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))

im.append(ax21.imshow(S_Q_prime_radec_db_minus[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax21.imshow(S_Q_prime_radec_db[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax31.imshow(S_U_prime_radec_db_minus[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax31.imshow(S_U_prime_radec_db[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax41.imshow(S_V_prime_radec_db_minus[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax41.imshow(S_V_prime_radec_db[:,:,0], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

# Column 2
im.append(ax12.imshow(S_I_prime_radec_db_minus[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax12.imshow(S_I_prime_radec_db[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax22.imshow(S_Q_prime_radec_db_minus[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))
im.append(ax22.imshow(S_Q_prime_radec_db[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))

im.append(ax32.imshow(S_U_prime_radec_db_minus[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax32.imshow(S_U_prime_radec_db[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax42.imshow(S_V_prime_radec_db_minus[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax42.imshow(S_V_prime_radec_db[:,:,1], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

# Column 3
im.append(ax13.imshow(S_I_prime_radec_db_minus[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax13.imshow(S_I_prime_radec_db[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax23.imshow(S_Q_prime_radec_db_minus[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax23.imshow(S_Q_prime_radec_db[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax33.imshow(S_U_prime_radec_db_minus[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))
im.append(ax33.imshow(S_U_prime_radec_db[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))

im.append(ax43.imshow(S_V_prime_radec_db_minus[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax43.imshow(S_V_prime_radec_db[:,:,2], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

# Column 4
im.append(ax14.imshow(S_I_prime_radec_db_minus[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax14.imshow(S_I_prime_radec_db[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax24.imshow(S_Q_prime_radec_db_minus[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax24.imshow(S_Q_prime_radec_db[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax34.imshow(S_U_prime_radec_db_minus[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='winter_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))
im.append(ax34.imshow(S_U_prime_radec_db[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='autumn_r', origin='lower', aspect='equal', vmin=V_min, vmax=V_max))

im.append(ax44.imshow(S_V_prime_radec_db_minus[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))
im.append(ax44.imshow(S_V_prime_radec_db[:,:,3], extent=(ra_min, ra_max, dec_min, dec_max), cmap='jet', origin='lower', aspect='equal', vmin=I_min, vmax=I_max))

# Definindo labels para eixo X e Y

ax41.set_xlabel('RA (deg)')

for ax in [ax11, ax21, ax31, ax41]:
    ax.set_ylabel('DEC (deg)')

# Remover rótulos e valores do eixo X exceto na primeira coluna
for ax in [ax12, ax13, ax14, ax22, ax23, ax24, ax32, ax33, ax34, ax42, ax43, ax44]:
    ax.set_xticks([])  # Remove os ticks do eixo X
    ax.set_xlabel('')   # Remove os rótulos do eixo X


#Para cada linha da quarta coluna, adicione as color bars lado a lado
cbar_ax1 = fig.add_axes([0.9, 0.7, 0.01, 0.18])  # Color bar para o primeiro conjunto (winter)
cbar1 = fig.colorbar(im[25], cax=cbar_ax1, ticks=[])

cbar_ax2 = fig.add_axes([0.91, 0.7, 0.01, 0.18])  # Color bar para o primeiro conjunto (autumn)
cbar2 = fig.colorbar(im[24], cax=cbar_ax2)
cbar2.set_label('dB', rotation=0, labelpad=2)  # Ajuste o rótulo se necessário

cbar_ax3 = fig.add_axes([0.9, 0.505, 0.01, 0.18])  # Color bar para o segundo conjunto (winter)
cbar3 = fig.colorbar(im[27], cax=cbar_ax3, ticks=[])

cbar_ax4 = fig.add_axes([0.91, 0.505, 0.01, 0.18])  # Color bar para o segundo conjunto (autumn)
cbar4 = fig.colorbar(im[26], cax=cbar_ax4)
cbar4.set_label('dB', rotation=0, labelpad=2)  # Ajuste o rótulo se necessário

cbar_ax5 = fig.add_axes([0.9, 0.312, 0.01, 0.18])  # Color bar para o terceiro conjunto (winter)
cbar5 = fig.colorbar(im[29], cax=cbar_ax5, ticks=[])

cbar_ax6 = fig.add_axes([0.91, 0.312, 0.01, 0.18])  # Color bar para o terceiro conjunto (autumn)
cbar6 = fig.colorbar(im[28], cax=cbar_ax6)
cbar6.set_label('dB', rotation=0, labelpad=2)  # Ajuste o rótulo se necessário

cbar_ax8 = fig.add_axes([0.9, 0.12, 0.01, 0.18])  # Color bar para o quarto conjunto (autumn)
cbar8 = fig.colorbar(im[30], cax=cbar_ax8)
cbar8.set_label('dB', rotation=0, labelpad=2)  # Ajuste o rótulo se necessário

plt.subplots_adjust(wspace=0, hspace=0) #plt.subplots_adjust(left=0.05, right=0.9, top=0.95, bottom=0.05) #

if save_mm_fig:
    print('saving...')
    plt.savefig(path_mm_fig + f'Mueller_Matrix_{frequencies[freq_index]}MHz.jpeg', dpi = 800) #, bbox_extra_artists=[cbar1, cbar2, cbar3, cbar4, cbar5, cbar6, cbar8])
    print('finished!')
plt.show()