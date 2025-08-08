
import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import tensorflow.keras.backend as K
import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.optimizers import SGD,Adam
from tensorflow.keras import callbacks
from tensorflow.keras.layers import Layer,Dense,Input
from tensorflow.keras.layers import Layer, Dense, Input, Conv1D, MaxPooling1D, Flatten, GlobalAveragePooling1D, Concatenate 
from tensorflow.keras.models import Model
from sklearn.metrics import confusion_matrix
from Common_Model import Common_Model
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import datetime
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from TIMNET import TIMNET


def smooth_labels(labels, factor=0.1):
    # smooth the labels
    labels *= (1 - factor)
    labels += (factor / labels.shape[1])
    return labels

class WeightLayer(Layer):
    def __init__(self, **kwargs):
        super(WeightLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.kernel = self.add_weight(name='kernel',
                                      shape=(input_shape[1],1),
                                      initializer='uniform',
                                      trainable=True)  
        super(WeightLayer, self).build(input_shape)  
 
    def call(self, x):
        tempx = tf.transpose(x,[0,2,1])
        x = K.dot(tempx,self.kernel)
        x = tf.squeeze(x,axis=-1)
        return  x
 
    def compute_output_shape(self, input_shape):
        return (input_shape[0],input_shape[2])
    
def softmax(x, axis=-1):
    ex = K.exp(x - K.max(x, axis=axis, keepdims=True))
    return ex/K.sum(ex, axis=axis, keepdims=True)

class TIMNET_Model(Common_Model):
    def __init__(self, args, input_shape, class_label, **params):
        super(TIMNET_Model,self).__init__(**params)
        self.args = args
        self.data_shape = input_shape
        self.num_classes = len(class_label)
        self.class_label = class_label
        self.matrix = []
        self.eva_matrix = []
        self.acc = 0
        print("TIMNET MODEL SHAPE:",input_shape)
    
    def create_model(self):
        self.inputs=Input(shape = (self.data_shape[0],self.data_shape[1]))
        self.multi_decision = TIMNET(nb_filters=self.args.filter_size,
                                kernel_size=self.args.kernel_size, 
                                nb_stacks=self.args.stack_size,
                                dilations=self.args.dilation_size,
                                dropout_rate=self.args.dropout,
                                activation = self.args.activation,
                                return_sequences=True, 
                                name='TIMNET')(self.inputs)

        self.decision = WeightLayer()(self.multi_decision)
        self.predictions = Dense(self.num_classes, activation='softmax')(self.decision) 
        
        self.model = Model(inputs = self.inputs, outputs = self.predictions)
        self.model.compile(loss = "categorical_crossentropy",
                           optimizer =Adam(learning_rate=self.args.lr, beta_1=self.args.beta1, beta_2=self.args.beta2, epsilon=1e-8),
                           metrics = ['accuracy'])
        self.model.load_weights('/home/system8-user1/TIM-Net_SER-main/TIM-Net_SER-main/Code/Models/SAVEE_44/10-fold_weights_best_1.hdf5')
        self.input2 = Input(shape = (self.data_shape[0],self.data_shape[1]))
        x = Conv1D(filters=16, kernel_size=(3), activation='relu')(self.input2)
        x = MaxPooling1D(pool_size=(2))(x)
        x = Conv1D(filters=32, kernel_size=(3), activation='relu')(x)
        x = GlobalAveragePooling1D()(x)
        x = Concatenate()([x,self.decision])
        x = Dense(self.num_classes, activation='softmax')(x) 
        self.model = Model(inputs = [self.inputs,self.input2], outputs = x)
        self.model.compile(loss = "categorical_crossentropy",
                           optimizer =Adam(learning_rate=self.args.lr, beta_1=self.args.beta1, beta_2=self.args.beta2, epsilon=1e-8),
                           metrics = ['accuracy'])
        print("Temporal create succes!")
        
    def train(self, x, y):

        filepath = self.args.model_path
        resultpath = self.args.result_path

        if not os.path.exists(filepath):
            os.mkdir(filepath)
        if not os.path.exists(resultpath):
            os.mkdir(resultpath)

        i=1
        now = datetime.datetime.now()
        now_time = datetime.datetime.strftime(now,'%Y-%m-%d_%H-%M-%S')
        kfold = KFold(n_splits=self.args.split_fold, shuffle=True, random_state=self.args.random_seed)
        avg_accuracy = 0
        avg_loss = 0
        
        for train, test in kfold.split(x, y):
            self.create_model()
          
            y[train] = smooth_labels(y[train], 0.1)
            folder_address = filepath+self.args.data+"_"+str(self.args.random_seed)+"_"+now_time
            if not os.path.exists(folder_address):
                os.mkdir(folder_address)
            weight_path=folder_address+'/'+str(self.args.split_fold)+"-fold_weights_best_"+str(i)+".hdf5"
            checkpoint = callbacks.ModelCheckpoint(weight_path, monitor='val_accuracy', verbose=1,save_weights_only=True,save_best_only=True,mode='max')
            max_acc = 0
            best_eva_list = []
            h = self.model.fit([x[train],x[train]], y[train],validation_data=([x[test],x[test]],  y[test]),batch_size = self.args.batch_size, epochs = self.args.epoch, verbose=1,callbacks=[checkpoint])
            self.model.load_weights(weight_path)
            best_eva_list = self.model.evaluate([x[test],x[test]],  y[test])
            avg_loss += best_eva_list[0]
            avg_accuracy += best_eva_list[1]
            print(str(i)+'_Model evaluation: ', best_eva_list,"   Now ACC:",str(round(avg_accuracy*10000)/100/i))
            i+=1
            y_pred_best = self.model.predict([x[test],x[test]])
            self.matrix.append(confusion_matrix(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1)))
            em = classification_report(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1), target_names=self.class_label,output_dict=True)
            self.eva_matrix.append(em)
            print(classification_report(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1), target_names=self.class_label))
            
            # plot epoch graph
            loss_values = []  # Empty list to store loss values for each epoch

            h = self.model.fit([x[train], x[train]], y[train], validation_data=([x[test], x[test]], y[test]),
                           batch_size=self.args.batch_size, epochs=self.args.epoch, verbose=1, callbacks=[checkpoint])

            loss_values = h.history['loss'] 
            plt.plot(range(1, self.args.epoch + 1), loss_values)
            plt.title('Epoch Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            #print('h1')
            plt.savefig(folder_address+'/'+'epoch_graph_fold'+'.png')
            #print('h2')
            plt.show()
            
            
        print("Average ACC:",avg_accuracy/self.args.split_fold)
        self.acc = avg_accuracy/self.args.split_fold
        writer = pd.ExcelWriter(resultpath+self.args.data+'_'+str(self.args.split_fold)+'fold_'+str(round(self.acc*10000)/100)+"_"+str(self.args.random_seed)+"_"+now_time+'.xlsx')
        for i,item in enumerate(self.matrix):
            temp = {}
            temp[" "] = self.class_label
            for j,l in enumerate(item):
                temp[self.class_label[j]]=item[j]
            data1 = pd.DataFrame(temp)
            data1.to_excel(writer,sheet_name=str(i), encoding='utf8')

            df = pd.DataFrame(self.eva_matrix[i]).transpose()
            df.to_excel(writer,sheet_name=str(i)+"_evaluate", encoding='utf8')
        writer.save()
        writer.close()

        self.matrix = []
        self.eva_matrix = []
        self.acc = 0
        self.trained = True
       
    
    def test(self, x, y, path):
        i=1
        kfold = KFold(n_splits=self.args.split_fold, shuffle=True, random_state=self.args.random_seed)
        avg_accuracy = 0
        avg_loss = 0
        x_feats = []
        y_labels = []
        for train, test in kfold.split(x, y):
            self.create_model()
            weight_path=path+'/'+str(self.args.split_fold)+"-fold_weights_best_"+str(i)+".hdf5"
            self.model.fit(x[train], y[train],validation_data=(x[test],  y[test]),batch_size = 64,epochs = 0,verbose=0)
            self.model.load_weights(weight_path)#+source_name+'_single_best.hdf5')
            best_eva_list = self.model.evaluate([x[test],x[test]],  y[test])
            avg_loss += best_eva_list[0]
            avg_accuracy += best_eva_list[1]
            print(str(i)+'_Model evaluation: ', best_eva_list,"   Now ACC:",str(round(avg_accuracy*10000)/100/i))
            i+=1
            y_pred_best = self.model.predict([x[test],x[test]])
            self.matrix.append(confusion_matrix(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1)))
            plt.figure(figsize=(10, 8))
            sns.heatmap(self.matrix[-1], annot=True, cmap="Blues", fmt="d")
            plt.xlabel("Predicted Labels")
            plt.ylabel("True Labels")
            plt.title("Confusion Matrix Heatmap")
            plt.savefig("heatmap_SAVEE"+str(i)+".png")
            plt.show()
            em = classification_report(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1), target_names=self.class_label,output_dict=True)
            self.eva_matrix.append(em)
            print(classification_report(np.argmax(y[test],axis=1),np.argmax(y_pred_best,axis=1), target_names=self.class_label))
            caps_layer_model = Model(inputs=self.model.input,
            outputs=self.model.get_layer(index=-2).output)
            feature_source = caps_layer_model.predict([x[test],x[test]])
            x_feats.append(feature_source)
            y_labels.append(y[test])
            print(f"Confusion matrix for Fold {kfold}:")
            print(confusion_matrix)
            print()
        x_feats = np.concatenate(x_feats, axis=0)
        y_labels = np.concatenate(y_labels, axis=0)
       

        # Perform t-SNE on the extracted features
        tsne = TSNE(n_components=2, random_state=self.args.random_seed)
        tsne_feats = tsne.fit_transform(x_feats)

        # Perform clustering on the t-SNE features
        kmeans = KMeans(n_clusters=self.args.num_cluster, random_state=self.args.random_seed)
        clusters = kmeans.fit_predict(tsne_feats)

        # Define the list of different marker shapes for each class
        shapes = ['o', 's', '^', 'v', 'D', 'p', '*', 'h']

        # Plot cluster graph
        plt.figure(figsize=(8, 6))  # Adjust the figure size if needed

        for label in range(8):  # Iterate over the range of 8 class labels
            class_indices = np.where(np.argmax(y_labels, axis=1) == label)[0]
            class_features = tsne_feats[class_indices]
            class_cluster_labels = clusters[class_indices]
            unique_clusters = np.unique(class_cluster_labels)
            
            for cluster_label in unique_clusters:
                cluster_indices = np.where(class_cluster_labels == cluster_label)[0]
                plt.scatter(class_features[cluster_indices, 0], class_features[cluster_indices, 1],
                            marker=shapes[label], label='Class ' + str(label) + ', Cluster ' + str(cluster_label))

            # Add legend with class labels
            plt.legend()

            plt.title('Cluster Graph')
            plt.xlabel('Feature Dimension 1')
            plt.ylabel('Feature Dimension 2')
            plt.savefig(path + '/cluster_graph.png')
            plt.close()

             # Collect features and labels for further analysis
        
       

        # Perform clustering on the extracted features
        print("Average ACC:",avg_accuracy/self.args.split_fold)
        self.acc = avg_accuracy/self.args.split_fold
        return x_feats, y_labels