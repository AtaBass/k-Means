import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from mpl_toolkits.mplot3d import Axes3D


###############################
def load_data():
    X = np.load("data/ex7_X.npy")
    return X

def plot_progress_kMeans(X, centroids, previous_centroids, idx, K, i):
    #plot the examples
    plot_data_points(X, idx)
    #plot the centroids as black 'x's
    plt.scatter(centroids[:, 0], centroids[:, 1], marker='x', c='k', linewidths=3)
    #plot history of the centroids with lines
    for j in range(centroids.shape[0]):
        draw_line(centroids[j, :], previous_centroids[j, :])
    
    plt.title("Iteration number %d" %i)

def plot_data_points(X, idx):
    
    cmap = ListedColormap(["red", "green", "blue"])
    c = cmap(idx)
    
    #idx have the same color
    plt.scatter(X[:, 0], X[:, 1], facecolors='none', edgecolors=c, linewidth=0.1, alpha=0.7)

def draw_line(p1, p2, style="-k", linewidth=1):
    plt.plot([p1[0], p2[0]], [p1[1], p2[1]], style, linewidth=linewidth)


###############################
def find_closest_centroids(X, centroids):
    #set K
    K = centroids.shape[0]
    idx = np.zeros(X.shape[0], dtype=int)

    for i in range(X.shape[0]):
        distance = []
        for j in range(centroids.shape[0]):
            #to calculate the distance between x[i] and centroids
            norm_ij = np.linalg.norm(X[i]-centroids[j])
            distance.append(norm_ij)
        #to find min distance
        idx[i] = np.argmin(distance)


    return idx


X = load_data()
print("First five elements of X are:\n", X[:5]) 
print('The shape of X is:', X.shape)

#initial set of 3centroids
initial_centroids = np.array([[3,3], [6,2], [8,5]])

#find closest centroids using initial_centroids
idx = find_closest_centroids(X, initial_centroids)

#print closest centroids for the first three elements
print("First three elements in idx are:", idx[:3])


def compute_centroids(X, idx, K):
    
    m, n = X.shape
    centroids = np.zeros((K, n))
    
    for k in range(K):   
        #X[i] assigned to centroids k
        points = X[idx == k]
        #mean of the points that assigned / to find new places of centroids
        centroids[k] = np.mean(points, axis = 0)
    
    return centroids

K = 3
centroids = compute_centroids(X, idx, K)

print("The centroids are:", centroids)


def run_kMeans(X, initial_centroids, max_iters=10, plot_progress=False):

    m,n = X.shape
    K = initial_centroids.shape[0]
    centroids = initial_centroids
    previous_centroids = centroids    
    idx = np.zeros(m)
    plt.figure(figsize=(8, 6))

    #k-means alogrithm
    for i in range(max_iters):
        
        print("K-Means iteration %d/%d" % (i, max_iters-1))
        #each X, assign it to the closest centroid
        idx = find_closest_centroids(X, centroids)
        
        if plot_progress:
            plot_progress_kMeans(X, centroids, previous_centroids, idx, K, i)
            previous_centroids = centroids
        #compute new centroids
        centroids = compute_centroids(X, idx, K)
    plt.show() 
    
    return centroids, idx

X = load_data()
#set initial centroids
initial_centroids = np.array([[3,3],[6,2],[8,5]])
#num of iter
max_iters = 10
#run k-means
centroids, idx = run_kMeans(X, initial_centroids, max_iters, plot_progress=True)


def kMeans_init_centroids(X, K): 
    #randomly reorder the examples
    randidx = np.random.permutation(X.shape[0])
    #take the first K examples as centroids
    centroids = X[randidx[:K]]
    
    return centroids

K = 3
max_iters = 10

#set initial centroids by picking random examples from the dataset
initial_centroids = kMeans_init_centroids(X, K)
#run k-Means
centroids, idx = run_kMeans(X, initial_centroids, max_iters, plot_progress=True)
