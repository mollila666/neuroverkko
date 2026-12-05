""" Neuroverkko """
import pickle
import numpy as np
import tensorflow as tf


class Neuroverkko:
    """
    neuroverkkoluokka tunnistaa kasin kirjoitettuja numeroita
    alustuksessa kerrosten lkm sekä neuroneiden lkm, piilokerrosten aktivointifunktio,
    Momentumin käyttö, L2 käyttö
    """
    def __init__(
        self,
        kerrokset=[784, 256, 128, 10],
        aktivointi = "Relu",
        momentum = True,
        L2 = True
    ):
        # arkkitehtuuri
        self.kerrokset = kerrokset
        self.W = []
        self.b = []
        self.v_W = []
        self.v_b = []
        # aktivointifunkrio
        self.aktivointi = aktivointi
        # aktivoidaanko momentum
        self.momentum = momentum
        # momentum kerroin
        self.momentum_kerroin = 0.9
        # aktivoidaanko L2
        self.l2 = L2
        # L2 kerroin
        self.l2_kerroin = 0.0005
        # tulokset, suorituskyky
        self.piirra ={
            "epoch": [],
            "koulutus_tarkkuus": [],
            "testi_tarkkuus": [],
            "havio": [],
            "painot": [],
            "oppimisnopeus": []
        }
        # häviö, tarkkuudet
        self.havio = None
        self.oikein_koulutus = None
        self.oikein_testi = None
        #
        # Ladataan MNIST tietokannasta data
        mnist_data = tf.keras.datasets.mnist.load_data()
        (self.x_koulutus, self.y_koulutus), (self.x_testi, self.y_testi) = mnist_data
        # Skaalataan pikseleiden arvot valille 0 - 1
        self.x_koulutus=self.x_koulutus/255.0
        self.x_testi=self.x_testi/255.0
        # Littea
        self.x_koulutus = self.x_koulutus.reshape(self.x_koulutus.shape[0], 28*28)
        self.x_testi = self.x_testi.reshape(self.x_testi.shape[0], 28*28)
        #
        # He-initialisaatio ReLU, normaalijakaumana painoille, vakiotermi 0
        #
        for i in range(len(self.kerrokset)-1):
            self.W.append(
              np.random.randn(self.kerrokset[i], self.kerrokset[i+1]) * np.sqrt(2/self.kerrokset[i])
            )
            self.b.append(np.zeros((1, self.kerrokset[i+1])))
            self.v_W.append(np.zeros_like(self.W[i]))
            self.v_b.append(np.zeros_like(self.b[i]))
    # ReLU aktivointifunktio ja derivaatta
    def relu(self, x):
        """ ReLU aktivointifunktio """
        return np.maximum(0, x)
    def relu_derivaatta(self, x):
        """ ReLU aktivointifunktion derivaatta """
        return (x > 0).astype(float)
    # ReLU leaky aktivointifunktio ja derivaatta
    def relu_leaky(self, x, alpha=0.01):
        """ ReLU leaky aktivointifunktio """
        return np.where(x > 0, x, alpha * x)
    def relu_leaky_derivaatta(self, x, alpha=0.01):
        """ ReLU leaky aktivointifunktion derivaatta """
        return np.where(x > 0, 1, alpha)
    # softmax aktivointifunktio
    def softmax(self, x):
        """softmax aktivointifunktio """
        e = np.exp(x - np.max(x, axis=1, keepdims=True))
        e = np.clip(e, 1e-12, None)
        return e / np.sum(e, axis=1, keepdims=True)
    # onehot muuttaa luokan numeron vektoriksi, jossa on vain yksi ykkönen oikeassa kohdassa
    def onehot(self, y, luokat):
        """ onehot """
        yk = np.zeros((len(y), luokat))
        yk[np.arange(len(y)), y] = 1
        return yk
    #
    # eteenpainsyotto, Forward propagation
    #
    def eteenpain(self, x0):
        """ eteenpäinsyöttö """
        self.a=[x0]
        self.z=[]
        viimeinen_i=len(self.W)-1
        for i in range(len(self.W)):
            z=self.a[-1]@self.W[i]+self.b[i]
            self.z.append(z)
            if i != viimeinen_i:
                if self.aktivointi == "Relu":
                    self.a.append(self.relu(z))
                else:
                    self.a.append(self.relu_leaky(z))
            else:
                self.a.append(self.softmax(z))
        return self.a[-1]
    #
    # vastavirta-algoritmi, Backpropagation
    #
    def taaksepain(self, x0, y0, lr):
        """ vastavirta-algoritmi """
        # erakoko
        m=x0.shape[0]
        # oikea arvo vektorina
        y_yksi=self.onehot(y0, self.kerrokset[-1])
        # virhetermi
        dz=self.a[-1]-y_yksi
        for i in reversed(range(len(self.W))):
            # L2 aktiivinen
            if self.l2:
                # L2-regularisoinnin gradientti 2 * l2_kerroin * W painoille
                dW = (self.a[i].T@dz)/m + 2*self.l2_kerroin*self.W[i]
            else:
                dW=self.a[i].T@dz/m
            # vakiotermi
            db = np.sum(dz, axis=0, keepdims=True) / m
            if i > 0:
                if self.aktivointi == "Relu":
                    dz=(dz@self.W[i].T)*self.relu_derivaatta(self.z[i-1])
                else:
                    dz=(dz@self.W[i].T)*self.relu_leaky_derivaatta(self.z[i-1])
            # momentum aktiivinen
            if self.momentum:
                # nopeus
                self.v_W[i] = self.momentum_kerroin * self.v_W[i] - lr * dW
                self.v_b[i] = self.momentum_kerroin * self.v_b[i] - lr * db
                # painot ja vakiotermi
                self.W[i] += self.v_W[i]
                self.b[i] += self.v_b[i]
            else:
                # painot ja vakiotermi
                self.W[i]-=lr*dW
                self.b[i]-=lr*db
    # Koulutus, epoch, eräkoko, oppimisnopeus
    def kouluta(self, epochs=30, era_koko=128, oppimisnopeus=0.01):
        """ Koulutus algoritmi """
        #koulutus
        for epoch in range(epochs):
            # sekoitus
            indeksit = np.random.permutation(len(self.x_koulutus))
            x_sekoitus = self.x_koulutus[indeksit]
            y_sekoitus = self.y_koulutus[indeksit]
            for i in range(0, len(x_sekoitus), era_koko):
                X_era = x_sekoitus[i:i+era_koko]
                y_era = y_sekoitus[i:i+era_koko]
                self.eteenpain(X_era)
                self.taaksepain(X_era, y_era, oppimisnopeus)
            # luokittelu koulutusdatalla
            ennusteet = self.eteenpain(x_sekoitus)
            luokittelu = np.argmax(ennusteet, axis=1)
            self.oikein_koulutus = np.mean(luokittelu == y_sekoitus)
            # luokittelu testidatalla
            ennusteet_testi = self.eteenpain(self.x_testi)
            luokittelu_testi = np.argmax(ennusteet_testi, axis=1)
            self.oikein_testi = np.mean(luokittelu_testi == self.y_testi)
            #lasketaan havio koulutusdatalla
            yksikuuma = self.onehot(y_sekoitus, self.kerrokset[-1])
            if self.l2:
                self.havio = -np.mean(np.sum(yksikuuma * np.log(ennusteet + 1e-8), axis=1)) + self.l2_kerroin*sum(np.linalg.norm(W)**2 for W in self.W)
            else:
                self.havio = -np.mean(np.sum(yksikuuma * np.log(ennusteet + 1e-8), axis=1))
            #lasketaan painot
            paino_normi = sum(np.linalg.norm(W) for W in self.W)
            #piirto data
            self.piirra["epoch"].append(epoch + 1)
            self.piirra["koulutus_tarkkuus"].append(self.oikein_koulutus)
            self.piirra["testi_tarkkuus"].append(self.oikein_testi)
            self.piirra["havio"].append(self.havio)
            self.piirra["painot"].append(paino_normi)
            self.piirra["oppimisnopeus"].append(oppimisnopeus)
            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Oppimisnopeus: {oppimisnopeus:.6f}, "
                f"Tarkkuus koulutus: {self.oikein_koulutus:.4f}, "
                f"Tarkkuus testi: {self.oikein_testi:.4f}, "
                f"Häviö: {self.havio:.4f}, "
                f"Painojen koko: {paino_normi:.2f}"
            )
    #Luokittelu
    def luokittele(self, kuva):
        """ Luokittelu """
        numerot=self.eteenpain(kuva)
        return np.argmax(numerot, axis=1)[0]
    #Mallin tallennus
    def tallenna_malli(self, tiedosto="neuroverkko_malli.pkl"):
        """ Mallin tallennus """
        with open(tiedosto, "wb") as f:
            pickle.dump((self.W, self.b, self.kerrokset), f)
    #Mallin lataaminen
    def lataa_malli(self, tiedosto="neuroverkko_malli.pkl"):
        """ Mallin lataaminen """
        with open(tiedosto, "rb") as f:
            self.W, self.b, self.kerrokset = pickle.load(f)
    #Tulosten tallennus
    def tallenna_tulokset(self, tiedosto):
        """ Tulosten tallennus """
        data = {
            "epoch": self.piirra["epoch"],
            "koulutus_tarkkuus": self.piirra["koulutus_tarkkuus"],
            "testi_tarkkuus": self.piirra["testi_tarkkuus"],
            "havio": self.piirra["havio"],
            "painot": self.piirra["painot"],
            "oppimisnopeus": self.piirra["oppimisnopeus"]
        }
        with open(tiedosto,"wb") as f:
            pickle.dump(data,f)
    #Tulosten lataaminen
    def lataa_tulokset(self,tiedosto):
        """ Tulosten lataaminen """
        with open(tiedosto,"rb") as f:
            return pickle.load(f)
