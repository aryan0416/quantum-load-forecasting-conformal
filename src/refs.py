"""Reference list (IEEE style) and numbering by first appearance."""
import re
AC = "Accessed: Dec. 23, 2026."
REFS = {
"hong": "T. Hong and S. Fan, “Probabilistic electric load forecasting: A tutorial review,” *Int. J. Forecast.*, vol. 32, no. 3, pp. 914–938, 2016, doi: 10.1016/j.ijforecast.2015.11.011.",
"habibi": "M. R. Habibi, S. Golestan, Y. Wu, J. M. Guerrero, and J. C. Vasquez, “Electrical load forecasting in power systems based on quantum computing using time series-based quantum artificial intelligence,” *Sci. Rep.*, vol. 15, Art. no. 7429, 2025, doi: 10.1038/s41598-025-89933-x.",
"curiel": "R. Curiël, A. M. M. Alsahag, and S. S. Mohammadi Ziabari, “Integrating climate and economic predictors in hybrid Prophet–(Q)LSTM models for sustainable national energy demand forecasting: Evidence from The Netherlands,” *Sustainability*, vol. 17, no. 19, Art. no. 8687, 2025, doi: 10.3390/su17198687.",
"odo": f"M. Odo, P. Pathak, N. Innan, and M. Shafique, “Quantum reservoir computing for short-term power load forecasting in resource-constrained energy systems,” 2026, *arXiv:2606.12806*. [Online]. Available: https://arxiv.org/abs/2606.12806",
"moola": "P. R. Moola, P. Nanjundiah, and M. Al Himali, “Hybrid quantum–classical models for day-ahead solar irradiance forecasting: A controlled benchmark across eight GCC and MENA sites,” *Technologies*, vol. 14, no. 12, Art. no. 877, 2026. [Online]. Available: https://www.mdpi.com/2227-7080/14/12/877",
"fellner": "T. Fellner, D. Kreplin, S. Tovey, and C. Holm, “Quantum vs. classical: A comprehensive benchmark study for predicting time series with variational quantum machine learning,” *Mach. Learn.: Sci. Technol.*, vol. 7, no. 1, Art. no. 010501, 2026, doi: 10.1088/2632-2153/ae365f.",
"bowles": "J. Bowles, S. Ahmed, and M. Schuld, “Better than classical? The subtle art of benchmarking quantum machine learning models,” 2024, *arXiv:2403.07059*. [Online]. Available: https://arxiv.org/abs/2403.07059",
"lei": "J. Lei, M. G’Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, “Distribution-free predictive inference for regression,” *J. Amer. Stat. Assoc.*, vol. 113, no. 523, pp. 1094–1111, 2018, doi: 10.1080/01621459.2017.1307116.",
"barber": "R. F. Barber, E. J. Candès, A. Ramdas, and R. J. Tibshirani, “Conformal prediction beyond exchangeability,” *Ann. Statist.*, vol. 51, no. 2, 2023, doi: 10.1214/23-AOS2276.",
"gibbs": "I. Gibbs and E. Candès, “Adaptive conformal inference under distribution shift,” in *Adv. Neural Inf. Process. Syst.*, vol. 34, 2021, pp. 1660–1672. [Online]. Available: https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html",
"zaffran": "M. Zaffran, O. Féron, Y. Goude, J. Josse, and A. Dieuleveut, “Adaptive conformal predictions for time series,” in *Proc. 39th Int. Conf. Mach. Learn. (ICML)*, PMLR vol. 162, 2022, pp. 25834–25866. [Online]. Available: https://proceedings.mlr.press/v162/zaffran22a.html",
"wanghyndman": "X. Wang and R. J. Hyndman, “Online conformal inference for multi-step time series forecasting,” 2024, *arXiv:2410.13115*. [Online]. Available: https://arxiv.org/abs/2410.13115",
"cqr": "Y. Romano, E. Patterson, and E. J. Candès, “Conformalized quantile regression,” in *Adv. Neural Inf. Process. Syst.*, vol. 32, 2019. [Online]. Available: https://proceedings.neurips.cc/paper_files/paper/2019/file/5103c3584b063c431bd1268e9b5e76fb-Paper.pdf",
"faustine": "A. Faustine and L. Pereira, “Conformal multilayer perceptron-based probabilistic net-load forecasting for low-voltage distribution systems with photovoltaic generation,” in *Proc. IEEE Int. Conf. Commun., Control, Comput. Technol. Smart Grids (SmartGridComm)*, 2024, pp. 59–64, doi: 10.1109/SmartGridComm60555.2024.10738106.",
"afuan": "L. Afuan, A. Darmawan, R. D. A. Plawirakusumah, and P. S. Wijanarko, “Robust probabilistic load forecasting for multi-energy buildings using issue-aware and conformally calibrated gradient boosting,” *Eng. Technol. Appl. Sci. Res.*, vol. 16, no. 4, pp. 37889–37897, 2026. [Online]. Available: https://etasr.com/index.php/ETASR/article/download/19588/6951",
"park": "S. Park and O. Simeone, “Quantum conformal prediction for reliable uncertainty quantification in quantum machine learning,” *IEEE Trans. Quantum Eng.*, vol. 5, 2024, doi: 10.1109/TQE.2023.3333224.",
"spencer": "D. Spencer, S. Nicholls, and M. Caprio, “Adaptive conformal prediction for quantum machine learning,” *Trans. Mach. Learn. Res.*, 2026. [Online]. Available: https://openreview.net/forum?id=ShkPB9OeEW",
"eia930": f"U.S. Energy Information Administration, “About the EIA-930 data.” {AC} [Online]. Available: https://www.eia.gov/electricity/930-content/about.html",
"pudl": f"Catalyst Cooperative, “Public Utility Data Liberation Project (PUDL),” release v2026.12.0, Registry of Open Data on AWS. {AC} [Online]. Available: https://registry.opendata.aws/catalyst-cooperative-pudl/",
"perez": "A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster, and J. I. Latorre, “Data re-uploading for a universal quantum classifier,” *Quantum*, vol. 4, Art. no. 226, 2020, doi: 10.22331/q-2020-02-06-226.",
"schuld": "M. Schuld, R. Sweke, and J. J. Meyer, “Effect of data encoding on the expressive power of variational quantum-machine-learning models,” *Phys. Rev. A*, vol. 103, Art. no. 032430, 2021, doi: 10.1103/PhysRevA.103.032430.",
"pennylane": "V. Bergholm *et al.*, “PennyLane: Automatic differentiation of hybrid quantum-classical computations,” 2018, *arXiv:1811.04968*. [Online]. Available: https://arxiv.org/abs/1811.04968",
"wangnibp": "S. Wang *et al.*, “Noise-induced barren plateaus in variational quantum algorithms,” *Nat. Commun.*, vol. 12, Art. no. 6961, 2021, doi: 10.1038/s41467-021-27045-6.",
"lstm": "S. Hochreiter and J. Schmidhuber, “Long short-term memory,” *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997, doi: 10.1162/neco.1997.9.8.1735.",
"lgbm": "G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017. [Online]. Available: https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf",
"ridge": "A. E. Hoerl and R. W. Kennard, “Ridge regression: Biased estimation for nonorthogonal problems,” *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970. [Online]. Available: https://www.stat.cmu.edu/technometrics/70-79/VOL-12-01/v1201055.pdf",
"adam": "D. P. Kingma and J. Ba, “Adam: A method for stochastic optimization,” in *Proc. 3rd Int. Conf. Learn. Represent. (ICLR)*, 2015. [Online]. Available: https://arxiv.org/abs/1412.6980",
"pytorch": "A. Paszke *et al.*, “PyTorch: An imperative style, high-performance deep learning library,” in *Adv. Neural Inf. Process. Syst.*, vol. 32, 2019. [Online]. Available: https://arxiv.org/abs/1912.01703",
"sklearn": "F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011. [Online]. Available: https://jmlr.org/papers/v12/pedregosa11a.html",
"hyndman": "R. J. Hyndman and A. B. Koehler, “Another look at measures of forecast accuracy,” *Int. J. Forecast.*, vol. 22, no. 4, pp. 679–688, 2006, doi: 10.1016/j.ijforecast.2006.03.001.",
"gneiting": "T. Gneiting and A. E. Raftery, “Strictly proper scoring rules, prediction, and estimation,” *J. Amer. Stat. Assoc.*, vol. 102, no. 477, pp. 359–378, 2007, doi: 10.1198/016214506000001437.",
"diebold": "F. X. Diebold, “Comparing predictive accuracy, twenty years later: A personal perspective on the use and abuse of Diebold–Mariano tests,” *J. Bus. Econ. Stat.*, vol. 33, no. 1, 2015, doi: 10.1080/07350015.2014.983236.",
"newey": "W. K. Newey and K. D. West, “A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix,” *Econometrica*, vol. 55, no. 3, pp. 703–708, 1987. [Online]. Available: https://ideas.repec.org/p/nbr/nberte/0055.html",
"holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979. [Online]. Available: https://bibbase.org/network/publication/holm-asimplesequentiallyrejectivemultipletestprocedure-1979",
"ercot": f"U.S. Energy Information Administration, “Weekly average load in ERCOT continues near record high,” *Today in Energy*, Sep. 3, 2026. {AC} [Online]. Available: https://www.eia.gov/todayinenergy/detail.php?id=68084",
}


class Cites:
    """Replace [@a;b;c] by IEEE numbers, assigned in order of first appearance."""
    def __init__(self): self.order = []

    def sub(self, text):
        def f(m):
            for k in m[1].split(";"):
                if k not in REFS: raise KeyError(k)
                if k not in self.order: self.order.append(k)
            n = sorted(self.order.index(k) + 1 for k in m[1].split(";")); out = []; i = 0
            while i < len(n):
                j = i
                while j + 1 < len(n) and n[j + 1] == n[j] + 1: j += 1
                out += [f"[{n[i]}]–[{n[j]}]"] if j - i >= 2 else [f"[{x}]" for x in n[i:j + 1]]
                i = j + 1
            return ", ".join(out)
        return re.sub(r"\[@([^\]]+)\]", f, text)

    def list(self):
        assert set(self.order) == set(REFS), set(REFS) - set(self.order)
        return [(i + 1, REFS[k]) for i, k in enumerate(self.order)]
