import numpy as np
from scipy.optimize import least_squares


class BMOTE:
    def __init__(
        self,
        p_init=np.array(
            [
                # TP9, on top of left ear, in mm
                [-83.19041614123581, -87.33163913595934, -0.0187472660237038],
                # AF7, forehead left, in mm
                [12.105926860025221, -49.47903430749682, 58.636256571557674],
                # AF8, forehead right, in mm
                [12.105926860025221, 49.47903430749682, 58.636256571557674],
                # TP10, on top of right ear, in mm
                [-83.19041614123581, 87.33163913595934, -0.0187472660237038],
            ]
        )
        * 0.001,
        dPD=0.063,
        D=0.600,
        r=0.012,
        C=25,
    ):
        """
        This class implements the Battery Model of the Eye (BMOTE) as described in the paper "EOG-Based Gaze Angle Estimation Using a Battery Model of the Eye" by N. Barbara et al. (2019).

        :param p_init: Initial values of the parameters p_i used during calibration.
        If fit is never called p_init will also be used when predicting. Shape: (n_electrodes, 3).
        :param dPD: Inter pupillary distance in meters.
        The default value is the mean of male and female median from: https://en.wikipedia.org/wiki/Pupillary_distance#Databases
        :param D: Distance to the screen in meters.
        :param r: Radius of the eye ball in meters.
        :param C: The constant I/4πσ, as explained in the paper with unit micro Volt meter.
        """

        self.p_init = p_init
        # If fit is never called p_init will also be used when predicting
        self.p = p_init

        self.dPD = dPD
        self.D = D
        self.r = r
        self.C = C

    def fit(self, X: np.ndarray, y: np.ndarray, use_deltaV=False):
        """
        This method estimates the electrode positions, by finding the optimal values of the parameters p_i
        that result in the smallest difference between the measured and the modelled voltages.

        :param X: Measured voltages at the electrodes. Shape: (n_samples, n_electrodes).
        :param y: Gaze angles. Shape: (n_samples, 2).
        """

        N_S = len(y) - 1

        ## Define the objective function
        def objective(p_i, i):
            diffs = []
            for k in range(N_S):
                if use_deltaV:
                    # Original (from the paper):
                    deltaVRecorded_i = X[k + 1, i] - X[k, i]
                    diff = self.deltaVModel_i(y[k], y[k + 1], p_i) - deltaVRecorded_i
                else:
                    # Alternative (ours):
                    diff = self.V_i(p_i, y[k, 0], y[k, 1]) - X[k, i]

                diffs.append(diff)

            return np.array(diffs)

        ## Minimize the objective function
        res = []
        p = []
        for i in range(self.p_init.shape[0]):
            res.append(
                least_squares(objective, self.p_init[i], method="lm", verbose=1, kwargs={"i": i})
            )
            p.append(res[-1].x)
            print(p[-1])

        self.p = np.array(p)

    def predict(self, x: np.ndarray):
        # Define objective function
        def objective(theta):
            VMod = []
            for i in range(self.p.shape[0]):
                VMod_i = self.V_i(self.p[i], theta[0], theta[1])
                VMod.append(VMod_i)

            return np.array(VMod) - x

        # Minimize the objective function
        theta_init = np.array([0, 0])
        res = least_squares(objective, theta_init, method="lm")

        return res.x

    # (Global) Gaze angle to (local) eye angle

    def phiLeft_h(self, theta_h):
        return np.arctan2(self.D * np.tan(theta_h) + self.dPD / 2, self.D)

    def phiRight_h(self, theta_h):
        return np.arctan2(self.D * np.tan(theta_h) - self.dPD / 2, self.D)

    def phiLeft_v(self, theta_v):
        return theta_v

    def phiRight_v(self, theta_v):
        return theta_v

    # (Local) eye angle to (local) cornea and retina position

    def pLeft_c(self, phiLeft_h, phiLeft_v):
        return np.array(
            [
                self.r * np.cos(phiLeft_h) * np.cos(phiLeft_v),
                self.r * np.sin(phiLeft_h) * np.cos(phiLeft_v) - self.dPD / 2,
                self.r * np.sin(phiLeft_v),
            ]
        )

    def pRight_c(self, phiRight_h, phiRight_v):
        return np.array(
            [
                self.r * np.cos(phiRight_h) * np.cos(phiRight_v),
                self.r * np.sin(phiRight_h) * np.cos(phiRight_v) + self.dPD / 2,
                self.r * np.sin(phiRight_v),
            ]
        )

    def pLeft_r(self, phiLeft_h, phiLeft_v):
        return np.array(
            [
                -self.r * np.cos(phiLeft_h) * np.cos(phiLeft_v),
                -self.r * np.sin(phiLeft_h) * np.cos(phiLeft_v) - self.dPD / 2,
                -self.r * np.sin(phiLeft_v),
            ]
        )

    def pRight_r(self, phiRight_h, phiRight_v):
        return np.array(
            [
                -self.r * np.cos(phiRight_h) * np.cos(phiRight_v),
                -self.r * np.sin(phiRight_h) * np.cos(phiRight_v) + self.dPD / 2,
                -self.r * np.sin(phiRight_v),
            ]
        )

    # Voltage at electrode i (according to the model)

    def V_i(self, p_i, theta_h, theta_v):
        pLeft_c = self.pLeft_c(self.phiLeft_h(theta_h), self.phiLeft_v(theta_v))
        pRight_c = self.pRight_c(self.phiRight_h(theta_h), self.phiRight_v(theta_v))
        pLeft_r = self.pLeft_r(self.phiLeft_h(theta_h), self.phiLeft_v(theta_v))
        pRight_r = self.pRight_r(self.phiRight_h(theta_h), self.phiRight_v(theta_v))

        VLeft_i = self.C * (1 / np.linalg.norm(pLeft_c - p_i) - 1 / np.linalg.norm(pLeft_r - p_i))
        VRight_i = self.C * (
            1 / np.linalg.norm(pRight_c - p_i) - 1 / np.linalg.norm(pRight_r - p_i)
        )

        return VLeft_i + VRight_i

    # Delta V between two gaze angles (according to the model)

    def deltaVModel_i(self, thetaStart, thetaFinal, p_i):
        VStart_i = self.V_i(
            p_i,
            thetaStart[0],
            thetaStart[1],
        )

        VFinal_i = self.V_i(
            p_i,
            thetaFinal[0],
            thetaFinal[1],
        )

        return VFinal_i - VStart_i
