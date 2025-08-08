import numpy as np
import tensorflow.keras.backend as K
import os
import tensorflow as tf
from tensorflow.keras.optimizers import SGD, Adam
from tensorflow.keras import callbacks
from tensorflow.keras.layers import Layer, Dense, Input, Conv2D, MaxPooling2D, Flatten
from tensorflow.keras.models import Model
from sklearn.metrics import confusion_matrix
from Common_Model import Common_Model
from sklearn.model_selection import KFold
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import datetime
import pandas as pd
import librosa
from tensorflow.keras.layers import Layer, Dense, Input, Reshape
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
                                      shape=(input_shape[1], 1),
                                      initializer='uniform',
                                      trainable=True)
        super(WeightLayer, self).build(input_shape)

    def call(self, x):
        tempx = tf.transpose(x, [0, 2, 1])
        x = K.dot(tempx, self.kernel)
        x = tf.squeeze(x, axis=-1)
        return x

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])


def softmax(x, axis=-1):
    ex = K.exp(x - K.max(x, axis=axis, keepdims=True))
    return ex / K.sum(ex, axis=axis, keepdims=True)


class TIMNET_Model(Common_Model):
    def __init__(self, args, input_shape, class_label, **params):
        super(TIMNET_Model, self).__init__(**params)
        self.args = args
        self.data_shape = input_shape
        self.num_classes = len(class_label)
        self.class_label = class_label
        self.matrix = []
        self.eva_matrix = []
        self.acc = 0
        print("TIMNET MODEL SHAPE:", input_shape)
        
    def create_model(self):
        self.inputs = Input(shape=(self.data_shape[0], self.data_shape[1]))
                # Add 2D CNN layers
        x = Reshape((self.data_shape[0], self.data_shape[1], 1))(self.inputs)
        x = Conv2D(filters=16, kernel_size=(3, 3), activation='relu')(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)
        x = Conv2D(filters=32, kernel_size=(3, 3), activation='relu')(x)
        x = MaxPooling2D(pool_size=(2, 2))(x)

        # Connect to the rest of the model
        self.multi_decision = TIMNET(nb_filters=self.args.filter_size,
                                    kernel_size=self.args.kernel_size,
                                    nb_stacks=self.args.stack_size,
                                    dilations=self.args.dilation_size,
                                    dropout_rate=self.args.dropout,
                                    activation=self.args.activation,
                                    return_sequences=True,
                                    name='TIMNET')(self.inputs)

        decision_reshaped = Reshape((self.data_shape[0], -1))(self.multi_decision)  # Reshape to (None, self.data_shape[0], -1)
        decision_tiled = tf.tile(decision_reshaped, [1, 1, self.data_shape[1]])  # Tile along the last axis

        self.decision = WeightLayer()(self.multi_decision)
        self.decision = tf.concat([self.decision, x], axis=-1)  # Concatenate with 2D CNN features
        self.predictions = Dense(self.num_classes, activation='softmax')(self.decision)

        self.model = Model(inputs=self.inputs, outputs=self.predictions)

        self.model.compile(loss="categorical_crossentropy",
                           optimizer=Adam(learning_rate=self.args.lr, beta_1=self.args.beta1,
                                         beta_2=self.args.beta2, epsilon=1e-8),
                           metrics=['accuracy'])
        ###########################
        print("Temporal create success!")
    def train(self, x, y):
        

        filepath = self.args.model_path
        resultpath = self.args.result_path

        if not os.path.exists(filepath):
            os.mkdir(filepath)
        if not os.path.exists(resultpath):
            os.mkdir(resultpath)

        i = 1
        now = datetime.datetime.now()
        now_time = datetime.datetime.strftime(now, '%Y-%m-%d_%H-%M-%S')
        kfold = KFold(n_splits=self.args.split_fold, shuffle=True, random_state=self.args.random_seed)
        avg_accuracy = 0
        avg_loss = 0
        for train, test in kfold.split(x, y):
            self.create_model()
            y[train] = smooth_labels(y[train], 0.1)
            folder_address = filepath + self.args.data + "_" + str(self.args.random_seed) + "_" + now_time
            if not os.path.exists(folder_address):
                os.mkdir(folder_address)
            weight_path = folder_address + '/' + str(self.args.split_fold) + '-fold_weights_best_' + str(i) + ".hdf5"
            checkpoint = callbacks.ModelCheckpoint(weight_path, monitor='val_accuracy', verbose=1,
                                                   save_weights_only=True, save_best_only=True, mode='max')
            max_acc = 0
            best_eva_list = []
            h = self.model.fit(x[train], y[train], validation_data=(x[test], y[test]), batch_size=self.args.batch_size,
                               epochs=self.args.epoch, verbose=1, callbacks=[checkpoint])
            self.model.load_weights(weight_path)
            best_eva_list = self.model.evaluate(x[test], y[test])
            avg_loss += best_eva_list[0]
            avg_accuracy += best_eva_list[1]
            print(str(i) + '_Model evaluation: ', best_eva_list, "   Now ACC:",
                  str(round(avg_accuracy * 10000) / 100 / i))
            i += 1
            y_pred_best = self.model.predict(x[test])
            self.matrix.append(confusion_matrix(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1)))
            em = classification_report(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1),
                                       target_names=self.class_label, output_dict=True)
            self.eva_matrix.append(em)
            print(classification_report(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1),
                                        target_names=self.class_label))

        print("Average ACC:", avg_accuracy / self.args.split_fold)
        self.acc = avg_accuracy / self.args.split_fold
        writer = pd.ExcelWriter(
            resultpath + self.args.data + '_' + str(self.args.split_fold) + 'fold_' + str(
                round(self.acc * 10000) / 100) + "_" + str(self.args.random_seed) + "_" + now_time + '.xlsx')
        for i, item in enumerate(self.matrix):
            temp = {}
            temp[" "] = self.class_label
            for j, l in enumerate(item):
                temp[self.class_label[j]] = item[j]
            data1 = pd.DataFrame(temp)
            data1.to_excel(writer, sheet_name=str(i), encoding='utf8')

            df = pd.DataFrame(self.eva_matrix[i]).transpose()
            df.to_excel(writer, sheet_name=str(i) + 'EVA', encoding='utf8')

        writer.save()
        writer.close()

        if self.args.save_result != "":
            model_json = self.model.to_json()
            with open(self.args.model_path + self.args.save_result + '.json', "w") as json_file:
                json_file.write(model_json)
            self.model.save_weights(self.args.model_path + self.args.save_result + '.h5')
            print("Model saved")
    def test(self, x, y, path):
        i = 1
        kfold = KFold(n_splits=self.args.split_fold, shuffle=True, random_state=self.args.random_seed)
        avg_accuracy = 0
        avg_loss = 0
        x_feats = []
        y_labels = []
        for train, test in kfold.split(x, y):
            self.create_model()
            weight_path = path + '/' + str(self.args.split_fold) + '-fold_weights_best_' + str(i) + ".hdf5"
            self.model.fit(x[train], y[train], validation_data=(x[test], y[test]), batch_size=64, epochs=0, verbose=0)
            self.model.load_weights(weight_path)
            best_eva_list = self.model.evaluate(x[test], y[test])
            avg_loss += best_eva_list[0]
            avg_accuracy += best_eva_list[1]
            print(str(i) + '_Model evaluation: ', best_eva_list, "   Now ACC:", str(round(avg_accuracy * 10000) / 100 / i))
            i += 1
            y_pred_best = self.model.predict(x[test])
            self.matrix.append(confusion_matrix(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1)))
            em = classification_report(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1),
                                    target_names=self.class_label, output_dict=True)
            self.eva_matrix.append(em)
            print(classification_report(np.argmax(y[test], axis=1), np.argmax(y_pred_best, axis=1),
                                        target_names=self.class_label))
            caps_layer_model = Model(inputs=self.model.input,
                                    outputs=self.model.get_layer(index=-2).output)
            feature_source = caps_layer_model.predict(x[test])
            x_feats.append(feature_source)
            y_labels.append(y[test])
        print("Average ACC:", avg_accuracy / self.args.split_fold)
        self.acc = avg_accuracy / self.args.split_fold
        return x_feats, y_labels

    
    def evaluate(self, x, y):

        best_eva_list = []
        y_pred_best = self.model.predict(x)
        best_eva_list = self.model.evaluate(x, y)
        print('Evaluation:', best_eva_list)
        self.matrix = confusion_matrix(np.argmax(y, axis=1), np.argmax(y_pred_best, axis=1))
        em = classification_report(np.argmax(y, axis=1), np.argmax(y_pred_best, axis=1),
                                   target_names=self.class_label, output_dict=True)
        self.eva_matrix.append(em)
        print(classification_report(np.argmax(y, axis=1), np.argmax(y_pred_best, axis=1),
                                    target_names=self.class_label))

        writer = pd.ExcelWriter(self.args.result_path + "Evaluate_" + str(round(self.acc * 10000) / 100) + "_" + str(
            self.args.random_seed) + "_" + datetime.datetime.now().strftime(
            '%Y-%m-%d_%H-%M-%S') + '.xlsx')
        temp = {}
        temp[" "] = self.class_label
        for j, l in enumerate(self.matrix):
            temp[self.class_label[j]] = self.matrix[j]
        data1 = pd.DataFrame(temp)
        data1.to_excel(writer, sheet_name=str(0), encoding='utf8')

        df = pd.DataFrame(self.eva_matrix[0]).transpose()
        df.to_excel(writer, sheet_name=str(0) + 'EVA', encoding='utf8')

        writer.save()
        writer.close()

        return best_eva_list
    
