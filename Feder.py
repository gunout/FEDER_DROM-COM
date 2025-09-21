import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class FEDERDROMAnalyzer:
    def __init__(self, territoire):
        self.territoire = territoire
        self.colors = ['#0055A4', '#0099D7', '#6DBF4A', '#FF7F00', '#E30613', 
                      '#6A0572', '#AB83A1', '#2A9D8F', '#F9A602', '#264653']
        
        self.start_year = 2014  # Début de la période de programmation FEDER
        self.end_year = 2027    # Fin de la période de programmation actuelle
        
        # Configuration spécifique à chaque territoire DROM-COM
        self.config = self._get_territoire_config()
        
    def _get_territoire_config(self):
        """Retourne la configuration spécifique pour chaque territoire DROM-COM"""
        configs = {
            "La Réunion": {
                "population": 860000,
                "pib_par_habitant": 21000,
                "taux_chomage": 18.5,
                "type": "DROM",
                "priorites": ["innovation", "transition_energetique", "inclusion_sociale", "competitivite_pme", "environnement"]
            },
            "Martinique": {
                "population": 375000,
                "pib_par_habitant": 23400,
                "taux_chomage": 15.8,
                "type": "DROM",
                "priorites": ["economie_circulaire", "tourisme_durable", "sante", "numerique", "agriculture"]
            },
            "Guadeloupe": {
                "population": 390000,
                "pib_par_habitant": 22500,
                "taux_chomage": 16.2,
                "type": "DROM",
                "priorites": ["energie_renouvelable", "gestion_risques", "formation", "economie_bleue", "mobilite"]
            },
            "Guyane": {
                "population": 290000,
                "pib_par_habitant": 15800,
                "taux_chomage": 19.3,
                "type": "DROM",
                "priorites": ["sante", "education", "infrastructures", "biodiversite", "developpement_durable"]
            },
            "Mayotte": {
                "population": 280000,
                "pib_par_habitant": 9600,
                "taux_chomage": 25.4,
                "type": "DROM",
                "priorites": ["acces_services", "formation_professionnelle", "sante", "assainissement", "agriculture"]
            },
            "Saint-Martin": {
                "population": 35000,
                "pib_par_habitant": 21500,
                "taux_chomage": 22.1,
                "type": "COM",
                "priorites": ["reconstruction", "tourisme", "resilience_climatique", "gestion_eau", "economie_locale"]
            },
            "Saint-Barthélemy": {
                "population": 9800,
                "pib_par_habitant": 38500,
                "taux_chomage": 8.7,
                "type": "COM",
                "priorites": ["environnement", "tourisme_haut_gamme", "energie", "gestion_dechets", "preservation_patrimoine"]
            },
            "Wallis-et-Futuna": {
                "population": 11500,
                "pib_par_habitant": 12500,
                "taux_chomage": 10.5,
                "type": "COM",
                "priorites": ["connectivite", "sante", "education", "peche_durable", "preservation_culture"]
            },
            "Polynésie française": {
                "population": 280000,
                "pib_par_habitant": 20300,
                "taux_chomage": 11.8,
                "type": "COM",
                "priorites": ["energie_renouvelable", "aquaculture", "tourisme", "recherche_marine", "adaptation_climatique"]
            },
            "Nouvelle-Calédonie": {
                "population": 270000,
                "pib_par_habitant": 32500,
                "taux_chomage": 9.2,
                "type": "COM",
                "priorites": ["innovation_miniere", "biodiversite", "formation", "numerique", "transition_energetique"]
            },
            # Configuration par défaut
            "default": {
                "population": 100000,
                "pib_par_habitant": 15000,
                "taux_chomage": 15.0,
                "type": "DROM",
                "priorites": ["developpement_durable", "inclusion_sociale", "innovation", "formation", "sante"]
            }
        }
        
        return configs.get(self.territoire, configs["default"])
    
    def generate_feder_data(self):
        """Génère des données FEDER pour le territoire"""
        print(f"🇪🇺 Génération des données FEDER pour {self.territoire}...")
        
        # Créer une base de données annuelle
        dates = pd.date_range(start=f'{self.start_year}-01-01', 
                             end=f'{self.end_year}-12-31', freq='Y')
        
        data = {'Annee': [date.year for date in dates]}
        
        # Données démographiques et économiques
        data['Population'] = self._simulate_population(dates)
        data['PIB_Par_Habitant'] = self._simulate_pib(dates)
        data['Taux_Chomage'] = self._simulate_chomage(dates)
        
        # Financements FEDER
        data['Budget_FEDER_Total'] = self._simulate_budget_total(dates)
        data['Budget_FEDER_EU'] = self._simulate_budget_eu(dates)
        data['Budget_Cofinancement'] = self._simulate_cofinancement(dates)
        
        # Répartition par axes prioritaires
        data['FEDER_Innovation'] = self._simulate_innovation_funding(dates)
        data['FEDER_Environnement'] = self._simulate_environment_funding(dates)
        data['FEDER_Social'] = self._simulate_social_funding(dates)
        data['FEDER_Competitivite'] = self._simulate_competitivite_funding(dates)
        data['FEDER_Formation'] = self._simulate_formation_funding(dates)
        data['FEDER_Infrastructures'] = self._simulate_infrastructures_funding(dates)
        
        # Indicateurs de résultats
        data['Projets_Finances'] = self._simulate_projets_finances(dates)
        data['Emplois_Crees'] = self._simulate_emplois_crees(dates)
        data['PME_Soutennes'] = self._simulate_pme_soutennes(dates)
        data['Formations_Realisees'] = self._simulate_formations_realisees(dates)
        
        # Indicateurs spécifiques selon les priorités du territoire
        for priorite in self.config["priorites"]:
            if priorite == "transition_energetique":
                data['Energie_Renouvelable_Installee'] = self._simulate_energie_renouvelable(dates)
            elif priorite == "sante":
                data['Equipements_Sante_Finances'] = self._simulate_equipements_sante(dates)
            elif priorite == "education":
                data['Equipements_Education_Finances'] = self._simulate_equipements_education(dates)
            elif priorite == "tourisme":
                data['Projets_Tourisme_Finances'] = self._simulate_projets_tourisme(dates)
            elif priorite == "agriculture":
                data['Projets_Agriculture_Finances'] = self._simulate_projets_agriculture(dates)
        
        df = pd.DataFrame(data)
        
        # Ajouter des tendances spécifiques au territoire
        self._add_territoire_trends(df)
        
        return df
    
    def _simulate_population(self, dates):
        """Simule la population du territoire"""
        base_population = self.config["population"]
        
        population = []
        for i, date in enumerate(dates):
            # Croissance démographique variable selon le territoire
            if self.config["type"] == "DROM":
                growth_rate = 0.012  # Croissance plus forte dans les DROM
            else:
                growth_rate = 0.008  # Croissance plus modérée dans les COM
                
            growth = 1 + growth_rate * i
            population.append(base_population * growth)
        
        return population
    
    def _simulate_pib(self, dates):
        """Simule le PIB par habitant"""
        base_pib = self.config["pib_par_habitant"]
        
        pib = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Croissance différente selon le territoire
            if self.config["type"] == "DROM":
                growth_rate = 0.018  # Croissance plus forte dans les DROM
            else:
                growth_rate = 0.015  # Croissance plus modérée dans les COM
                
            # Effet des programmes FEDER sur la croissance
            feder_effect = 0.002 * i  # Effet cumulatif des investissements FEDER
            
            growth = 1 + (growth_rate + feder_effect) * i
            pib.append(base_pib * growth)
        
        return pib
    
    def _simulate_chomage(self, dates):
        """Simule le taux de chômage"""
        base_chomage = self.config["taux_chomage"]
        
        chomage = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Réduction progressive du chômage grâce aux programmes FEDER
            reduction = 0.5 * i  # Réduction annuelle moyenne
            
            # Variations selon les périodes
            if 2015 <= year <= 2017:
                variation = -0.8  # Période de réduction plus forte
            elif 2020 <= year <= 2021:
                variation = 2.5   # Impact COVID
            elif year >= 2022:
                variation = -1.2  # Reprise post-COVID
            else:
                variation = -0.5  # Réduction régulière
                
            chomage.append(max(5.0, min(30.0, base_chomage + variation - reduction)))
        
        return chomage
    
    def _simulate_budget_total(self, dates):
        """Simule le budget FEDER total"""
        # Base de calcul selon la population et le PIB
        base_budget = self.config["population"] * 0.8  # Environ 0.8€ par habitant
        
        budget = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Augmentation progressive des budgets
            if year < 2016:
                multiplier = 0.8
            elif year < 2020:
                multiplier = 1.0
            elif year < 2023:
                multiplier = 1.2
            else:
                multiplier = 1.4
                
            # Ajustements selon les priorités
            priority_multiplier = 1.0
            if "innovation" in self.config["priorites"]:
                priority_multiplier *= 1.1
            if "transition_energetique" in self.config["priorites"]:
                priority_multiplier *= 1.15
                
            budget.append(base_budget * multiplier * priority_multiplier)
        
        return budget
    
    def _simulate_budget_eu(self, dates):
        """Simule la part UE du budget FEDER"""
        eu_share = []
        for i, date in enumerate(dates):
            # Part UE généralement entre 50% et 85% selon les territoires
            if self.config["type"] == "DROM":
                share = 0.75  # Taux plus élevé pour les DROM
            else:
                share = 0.60  # Taux plus bas pour les COM
                
            eu_share.append(self._simulate_budget_total([date])[0] * share)
        
        return eu_share
    
    def _simulate_cofinancement(self, dates):
        """Simule la part de cofinancement local"""
        cofinancement = []
        for i, date in enumerate(dates):
            cofinancement.append(self._simulate_budget_total([date])[0] - self._simulate_budget_eu([date])[0])
        
        return cofinancement
    
    def _simulate_innovation_funding(self, dates):
        """Simule le financement innovation"""
        innovation = []
        for i, date in enumerate(dates):
            base_innovation = self._simulate_budget_total([date])[0] * 0.25  # 25% du budget total
            
            # Ajustements selon les priorités
            if "innovation" in self.config["priorites"]:
                base_innovation *= 1.3
                
            innovation.append(base_innovation)
        
        return innovation
    
    def _simulate_environment_funding(self, dates):
        """Simule le financement environnement"""
        environment = []
        for i, date in enumerate(dates):
            base_environment = self._simulate_budget_total([date])[0] * 0.20  # 20% du budget total
            
            # Ajustements selon les priorités
            if "environnement" in self.config["priorites"] or "transition_energetique" in self.config["priorites"]:
                base_environment *= 1.4
                
            environment.append(base_environment)
        
        return environment
    
    def _simulate_social_funding(self, dates):
        """Simule le financement social"""
        social = []
        for i, date in enumerate(dates):
            base_social = self._simulate_budget_total([date])[0] * 0.15  # 15% du budget total
            
            # Ajustements selon les priorités
            if "inclusion_sociale" in self.config["priorites"]:
                base_social *= 1.5
                
            social.append(base_social)
        
        return social
    
    def _simulate_competitivite_funding(self, dates):
        """Simule le financement compétitivité"""
        competitivite = []
        for i, date in enumerate(dates):
            base_competitivite = self._simulate_budget_total([date])[0] * 0.20  # 20% du budget total
            
            # Ajustements selon les priorités
            if "competitivite_pme" in self.config["priorites"]:
                base_competitivite *= 1.3
                
            competitivite.append(base_competitivite)
        
        return competitivite
    
    def _simulate_formation_funding(self, dates):
        """Simule le financement formation"""
        formation = []
        for i, date in enumerate(dates):
            base_formation = self._simulate_budget_total([date])[0] * 0.10  # 10% du budget total
            
            # Ajustements selon les priorités
            if "formation" in self.config["priorites"]:
                base_formation *= 1.6
                
            formation.append(base_formation)
        
        return formation
    
    def _simulate_infrastructures_funding(self, dates):
        """Simule le financement infrastructures"""
        infrastructures = []
        for i, date in enumerate(dates):
            base_infrastructures = self._simulate_budget_total([date])[0] * 0.10  # 10% du budget total
            
            # Ajustements selon les priorités
            if "infrastructures" in self.config["priorites"]:
                base_infrastructures *= 1.8
                
            infrastructures.append(base_infrastructures)
        
        return infrastructures
    
    def _simulate_projets_finances(self, dates):
        """Simule le nombre de projets financés"""
        projets = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Base de calcul selon le budget
            base_projets = self._simulate_budget_total([date])[0] / 0.5  # Environ 0.5M€ par projet en moyenne
            
            # Ajustements selon les périodes
            if year < 2016:
                multiplier = 0.7  # Démarrage progressif
            elif year < 2020:
                multiplier = 1.0
            elif year < 2023:
                multiplier = 1.2
            else:
                multiplier = 1.5
                
            projets.append(base_projets * multiplier)
        
        return projets
    
    def _simulate_emplois_crees(self, dates):
        """Simule le nombre d'emplois créés"""
        emplois = []
        for i, date in enumerate(dates):
            # Base de calcul selon les projets
            base_emplois = self._simulate_projets_finances([date])[0] * 2.5  # Environ 2.5 emplois par projet
            
            emplois.append(base_emplois)
        
        return emplois
    
    def _simulate_pme_soutennes(self, dates):
        """Simule le nombre de PME soutenues"""
        pme = []
        for i, date in enumerate(dates):
            # Base de calcul selon les projets
            base_pme = self._simulate_projets_finances([date])[0] * 0.6  # Environ 60% des projets concernent des PME
            
            pme.append(base_pme)
        
        return pme
    
    def _simulate_formations_realisees(self, dates):
        """Simule le nombre de formations réalisées"""
        formations = []
        for i, date in enumerate(dates):
            # Base de calcul selon le budget formation
            base_formations = self._simulate_formation_funding([date])[0] / 0.01  # Environ 10k€ par formation
            
            formations.append(base_formations)
        
        return formations
    
    def _simulate_energie_renouvelable(self, dates):
        """Simule la capacité d'énergie renouvelable installée (en MW)"""
        energie = []
        for i, date in enumerate(dates):
            year = date.year
            
            # Croissance progressive
            if year < 2016:
                capacity = 5 + i * 2
            elif year < 2020:
                capacity = 15 + (i-2) * 3
            elif year < 2023:
                capacity = 27 + (i-5) * 5
            else:
                capacity = 42 + (i-8) * 7
                
            # Ajustements selon les priorités
            if "transition_energetique" in self.config["priorites"]:
                capacity *= 1.5
                
            energie.append(capacity)
        
        return energie
    
    def _simulate_equipements_sante(self, dates):
        """Simule le nombre d'équipements de santé financés"""
        equipements = []
        for i, date in enumerate(dates):
            # Base de calcul selon le budget
            base_equipements = self._simulate_budget_total([date])[0] * 0.1 / 0.2  # 10% du budget, 200k€ par équipement
            
            # Ajustements selon les priorités
            if "sante" in self.config["priorites"]:
                base_equipements *= 1.8
                
            equipements.append(base_equipements)
        
        return equipements
    
    def _simulate_equipements_education(self, dates):
        """Simule le nombre d'équipements d'éducation financés"""
        equipements = []
        for i, date in enumerate(dates):
            # Base de calcul selon le budget
            base_equipements = self._simulate_budget_total([date])[0] * 0.08 / 0.15  # 8% du budget, 150k€ par équipement
            
            # Ajustements selon les priorités
            if "education" in self.config["priorites"]:
                base_equipements *= 2.0
                
            equipements.append(base_equipements)
        
        return equipements
    
    def _simulate_projets_tourisme(self, dates):
        """Simule le nombre de projets tourisme financés"""
        projets = []
        for i, date in enumerate(dates):
            # Base de calcul selon le budget
            base_projets = self._simulate_budget_total([date])[0] * 0.12 / 0.4  # 12% du budget, 400k€ par projet
            
            # Ajustements selon les priorités
            if "tourisme" in self.config["priorites"]:
                base_projets *= 1.7
                
            projets.append(base_projets)
        
        return projets
    
    def _simulate_projets_agriculture(self, dates):
        """Simule le nombre de projets agriculture financés"""
        projets = []
        for i, date in enumerate(dates):
            # Base de calcul selon le budget
            base_projets = self._simulate_budget_total([date])[0] * 0.09 / 0.3  # 9% du budget, 300k€ par projet
            
            # Ajustements selon les priorités
            if "agriculture" in self.config["priorites"]:
                base_projets *= 1.9
                
            projets.append(base_projets)
        
        return projets
    
    def _add_territoire_trends(self, df):
        """Ajoute des tendances spécifiques au territoire"""
        for i, row in df.iterrows():
            year = row['Annee']
            
            # Période de programmation 2014-2020
            if 2014 <= year <= 2020:
                df.loc[i, 'Budget_FEDER_Total'] *= 1.1  # Budget légèrement plus élevé
                
            # Transition vers la programmation 2021-2027
            if year >= 2021:
                df.loc[i, 'Budget_FEDER_Total'] *= 1.25  # Augmentation du budget
                df.loc[i, 'FEDER_Innovation'] *= 1.3     # Accent sur l'innovation
                df.loc[i, 'FEDER_Environnement'] *= 1.4  # Accent sur l'environnement
            
            # Impact COVID-19 (2020-2021)
            if 2020 <= year <= 2021:
                df.loc[i, 'Projets_Finances'] *= 0.85    # Ralentissement des projets
                df.loc[i, 'Emplois_Crees'] *= 0.8        # Impact sur l'emploi
            
            # Plans de relance post-COVID (2022-2023)
            if year >= 2022:
                df.loc[i, 'Budget_FEDER_Total'] *= 1.15  # Plans de relance
                df.loc[i, 'Projets_Finances'] *= 1.2     # Accélération des projets
    
    def create_feder_analysis(self, df):
        """Crée une analyse complète des fonds FEDER pour le territoire"""
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 24))
        
        # 1. Évolution des financements FEDER
        ax1 = plt.subplot(4, 2, 1)
        self._plot_feder_evolution(df, ax1)
        
        # 2. Répartition des financements par axe
        ax2 = plt.subplot(4, 2, 2)
        self._plot_feder_repartition(df, ax2)
        
        # 3. Impact économique
        ax3 = plt.subplot(4, 2, 3)
        self._plot_impact_economique(df, ax3)
        
        # 4. Résultats des projets
        ax4 = plt.subplot(4, 2, 4)
        self._plot_resultats_projets(df, ax4)
        
        # 5. Comparaison budget UE vs cofinancement
        ax5 = plt.subplot(4, 2, 5)
        self._plot_financement_comparaison(df, ax5)
        
        # 6. Indicateurs socio-économiques
        ax6 = plt.subplot(4, 2, 6)
        self._plot_indicateurs_socioeconomiques(df, ax6)
        
        # 7. Priorités spécifiques du territoire
        ax7 = plt.subplot(4, 2, 7)
        self._plot_priorites_territoire(df, ax7)
        
        # 8. Efficacité des investissements
        ax8 = plt.subplot(4, 2, 8)
        self._plot_efficacite_investissements(df, ax8)
        
        plt.suptitle(f'Analyse des Fonds FEDER - {self.territoire} ({self.start_year}-{self.end_year})', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{self.territoire}_feder_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Générer les insights
        self._generate_feder_insights(df)
    
    def _plot_feder_evolution(self, df, ax):
        """Plot de l'évolution des financements FEDER"""
        ax.plot(df['Annee'], df['Budget_FEDER_Total'], label='Budget Total', 
               linewidth=2, color='#0055A4', alpha=0.8)
        ax.plot(df['Annee'], df['Budget_FEDER_EU'], label='Contribution UE', 
               linewidth=2, color='#0099D7', alpha=0.8)
        ax.plot(df['Annee'], df['Budget_Cofinancement'], label='Cofinancement', 
               linewidth=2, color='#6DBF4A', alpha=0.8)
        
        ax.set_title('Évolution des Financements FEDER (M€)', 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_feder_repartition(self, df, ax):
        """Plot de la répartition des financements par axe"""
        years = df['Annee']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['FEDER_Innovation', 'FEDER_Environnement', 'FEDER_Social', 
                     'FEDER_Competitivite', 'FEDER_Formation', 'FEDER_Infrastructures']
        colors = ['#0055A4', '#0099D7', '#6DBF4A', '#FF7F00', '#E30613', '#6A0572']
        labels = ['Innovation', 'Environnement', 'Social', 'Compétitivité', 'Formation', 'Infrastructures']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Répartition des Financements par Axe (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_impact_economique(self, df, ax):
        """Plot de l'impact économique"""
        ax.plot(df['Annee'], df['PIB_Par_Habitant'], label='PIB par habitant (€)', 
               linewidth=2, color='#0055A4', alpha=0.8)
        
        ax.set_title('Impact Économique - PIB par Habitant', 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('PIB par habitant (€)', color='#0055A4')
        ax.tick_params(axis='y', labelcolor='#0055A4')
        ax.grid(True, alpha=0.3)
        
        # Taux de chômage en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Chomage'], label='Taux de chômage (%)', 
                linewidth=2, color='#E30613', alpha=0.8)
        ax2.set_ylabel('Taux de chômage (%)', color='#E30613')
        ax2.tick_params(axis='y', labelcolor='#E30613')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_resultats_projets(self, df, ax):
        """Plot des résultats des projets"""
        ax.plot(df['Annee'], df['Projets_Finances'], label='Projets financés', 
               linewidth=2, color='#0055A4', alpha=0.8)
        ax.plot(df['Annee'], df['Emplois_Crees'], label='Emplois créés', 
               linewidth=2, color='#0099D7', alpha=0.8)
        ax.plot(df['Annee'], df['PME_Soutennes'], label='PME soutenues', 
               linewidth=2, color='#6DBF4A', alpha=0.8)
        
        ax.set_title('Résultats des Projets FEDER', fontsize=12, fontweight='bold')
        ax.set_ylabel('Nombre')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_financement_comparaison(self, df, ax):
        """Plot de la comparaison budget UE vs cofinancement"""
        years = df['Annee']
        width = 0.8
        
        bottom = np.zeros(len(years))
        categories = ['Budget_FEDER_EU', 'Budget_Cofinancement']
        colors = ['#0055A4', '#6DBF4A']
        labels = ['Contribution UE', 'Cofinancement local']
        
        for i, category in enumerate(categories):
            ax.bar(years, df[category], width, label=labels[i], bottom=bottom, color=colors[i])
            bottom += df[category]
        
        ax.set_title('Répartition UE / Cofinancement (M€)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Montants (M€)')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    def _plot_indicateurs_socioeconomiques(self, df, ax):
        """Plot des indicateurs socio-économiques"""
        ax.plot(df['Annee'], df['Population'], label='Population', 
               linewidth=2, color='#0055A4', alpha=0.8)
        
        ax.set_title('Évolution Démographique', fontsize=12, fontweight='bold')
        ax.set_ylabel('Population', color='#0055A4')
        ax.tick_params(axis='y', labelcolor='#0055A4')
        ax.grid(True, alpha=0.3)
        
        # Taux de chômage en second axe
        ax2 = ax.twinx()
        ax2.plot(df['Annee'], df['Taux_Chomage'], label='Taux de chômage (%)', 
                linewidth=2, color='#E30613', alpha=0.8)
        ax2.set_ylabel('Taux de chômage (%)', color='#E30613')
        ax2.tick_params(axis='y', labelcolor='#E30613')
        
        # Combiner les légendes
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
    
    def _plot_priorites_territoire(self, df, ax):
        """Plot des priorités spécifiques du territoire"""
        # Sélectionner les indicateurs en fonction des priorités du territoire
        indicators = []
        labels = []
        colors = ['#0055A4', '#0099D7', '#6DBF4A', '#FF7F00', '#E30613']
        
        if "transition_energetique" in self.config["priorites"] and 'Energie_Renouvelable_Installee' in df.columns:
            indicators.append('Energie_Renouvelable_Installee')
            labels.append('Énergie renouvelable (MW)')
        if "sante" in self.config["priorites"] and 'Equipements_Sante_Finances' in df.columns:
            indicators.append('Equipements_Sante_Finances')
            labels.append('Équipements santé')
        if "education" in self.config["priorites"] and 'Equipements_Education_Finances' in df.columns:
            indicators.append('Equipements_Education_Finances')
            labels.append('Équipements éducation')
        if "tourisme" in self.config["priorites"] and 'Projets_Tourisme_Finances' in df.columns:
            indicators.append('Projets_Tourisme_Finances')
            labels.append('Projets tourisme')
        if "agriculture" in self.config["priorites"] and 'Projets_Agriculture_Finances' in df.columns:
            indicators.append('Projets_Agriculture_Finances')
            labels.append('Projets agriculture')
        
        # Tracer les indicateurs
        for i, indicator in enumerate(indicators):
            ax.plot(df['Annee'], df[indicator], label=labels[i], 
                   linewidth=2, color=colors[i % len(colors)], alpha=0.8)
        
        ax.set_title('Priorités Spécifiques du Territoire', fontsize=12, fontweight='bold')
        ax.set_ylabel('Valeurs')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_efficacite_investissements(self, df, ax):
        """Plot de l'efficacité des investissements"""
        # Calculer l'efficacité (emplois créés par million d'euros)
        efficacite = []
        for i, row in df.iterrows():
            if row['Budget_FEDER_Total'] > 0:
                efficacite.append(row['Emplois_Crees'] / row['Budget_FEDER_Total'])
            else:
                efficacite.append(0)
        
        ax.plot(df['Annee'], efficacite, label='Emplois par M€ investi', 
               linewidth=2, color='#0055A4', alpha=0.8)
        
        ax.set_title('Efficacité des Investissements FEDER', fontsize=12, fontweight='bold')
        ax.set_ylabel('Emplois créés par M€')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _generate_feder_insights(self, df):
        """Génère des insights analytiques sur les fonds FEDER"""
        print(f"🇪🇺 INSIGHTS ANALYTIQUES - Fonds FEDER - {self.territoire}")
        print("=" * 70)
        
        # 1. Statistiques de base
        print("\n1. 📈 STATISTIQUES GÉNÉRALES:")
        total_budget = df['Budget_FEDER_Total'].sum()
        eu_contribution = df['Budget_FEDER_EU'].sum()
        cofinancement = df['Budget_Cofinancement'].sum()
        avg_projets = df['Projets_Finances'].mean()
        
        print(f"Budget total FEDER ({self.start_year}-{self.end_year}): {total_budget:.2f} M€")
        print(f"Contribution UE: {eu_contribution:.2f} M€ ({eu_contribution/total_budget*100:.1f}%)")
        print(f"Cofinancement local: {cofinancement:.2f} M€ ({cofinancement/total_budget*100:.1f}%)")
        print(f"Projets financés en moyenne par an: {avg_projets:.0f}")
        
        # 2. Impact économique
        print("\n2. 📊 IMPACT ÉCONOMIQUE:")
        pib_growth = ((df['PIB_Par_Habitant'].iloc[-1] / 
                      df['PIB_Par_Habitant'].iloc[0]) - 1) * 100
        chomage_change = df['Taux_Chomage'].iloc[0] - df['Taux_Chomage'].iloc[-1]
        total_emplois = df['Emplois_Crees'].sum()
        
        print(f"Croissance du PIB/habitant ({self.start_year}-{self.end_year}): {pib_growth:.1f}%")
        print(f"Évolution du chômage ({self.start_year}-{self.end_year}): {chomage_change:+.1f} points")
        print(f"Emplois créés au total: {total_emplois:.0f}")
        
        # 3. Répartition des fonds
        print("\n3. 📋 RÉPARTITION DES FONDS:")
        innovation_share = (df['FEDER_Innovation'].sum() / total_budget) * 100
        environnement_share = (df['FEDER_Environnement'].sum() / total_budget) * 100
        social_share = (df['FEDER_Social'].sum() / total_budget) * 100
        
        print(f"Part de l'innovation: {innovation_share:.1f}%")
        print(f"Part de l'environnement: {environnement_share:.1f}%")
        print(f"Part du social: {social_share:.1f}%")
        
        # 4. Spécificités du territoire
        print(f"\n4. 🌟 SPÉCIFICITÉS DE {self.territoire.upper()}:")
        print(f"Type de territoire: {self.config['type']}")
        print(f"Priorités FEDER: {', '.join(self.config['priorites'])}")
        
        # 5. Événements marquants
        print("\n5. 📅 ÉVÉNEMENTS MARQUANTS:")
        print("• 2014-2020: Période de programmation FEDER")
        print("• 2020: Impact de la crise COVID-19 sur les projets")
        print("• 2021-2027: Nouvelle période de programmation avec accent sur:")
        print("  - Transition verte et numérique")
        print("  - Innovation et compétitivité des PME")
        print("  - Cohésion sociale et territoriale")
        
        # 6. Recommandations stratégiques
        print("\n6. 💡 RECOMMANDATIONS STRATÉGIQUES:")
        if self.config["type"] == "DROM":
            print("• Renforcer l'innovation et la compétitivité des entreprises locales")
            print("• Accélérer la transition énergétique et écologique")
            print("• Développer les infrastructures numériques et de mobilité")
            print("• Soutenir l'inclusion sociale et la formation professionnelle")
        else:
            print("• Adapter les programmes aux spécificités des COM")
            print("• Renforcer la connectivité et les liaisons aériennes/maritimes")
            print("• Préserver la biodiversité et les écosystèmes uniques")
            print("• Développer le tourisme durable et les filières locales")
        
        # Recommandations spécifiques selon les priorités
        if "transition_energetique" in self.config["priorites"]:
            print("• Développer les énergies renouvelables et l'autonomie énergétique")
        if "sante" in self.config["priorites"]:
            print("• Moderniser les infrastructures de santé et l'accès aux soins")
        if "education" in self.config["priorites"]:
            print("• Renforcer l'éducation, la formation et la recherche")
        if "tourisme" in self.config["priorites"]:
            print("• Soutenir le tourisme durable et les filières culturelles")
        if "agriculture" in self.config["priorites"]:
            print("• Développer l'agriculture durable et les circuits courts")

def main():
    """Fonction principale pour l'analyse FEDER des DROM-COM"""
    # Liste des territoires DROM-COM
    territoires = [
        "La Réunion", "Martinique", "Guadeloupe", "Guyane", "Mayotte",
        "Saint-Martin", "Saint-Barthélemy", "Wallis-et-Futuna", 
        "Polynésie française", "Nouvelle-Calédonie"
    ]
    
    print("🇪🇺 ANALYSE DES FONDS FEDER POUR LES DROM-COM (2014-2027)")
    print("=" * 70)
    
    # Demander à l'utilisateur de choisir un territoire
    print("Liste des territoires disponibles:")
    for i, territoire in enumerate(territoires, 1):
        print(f"{i}. {territoire}")
    
    try:
        choix = int(input("\nChoisissez le numéro du territoire à analyser: "))
        if choix < 1 or choix > len(territoires):
            raise ValueError
        territoire_selectionne = territoires[choix-1]
    except (ValueError, IndexError):
        print("Choix invalide. Sélection de La Réunion par défaut.")
        territoire_selectionne = "La Réunion"
    
    # Initialiser l'analyseur
    analyzer = FEDERDROMAnalyzer(territoire_selectionne)
    
    # Générer les données
    feder_data = analyzer.generate_feder_data()
    
    # Sauvegarder les données
    output_file = f'{territoire_selectionne}_feder_data_2014_2027.csv'
    feder_data.to_csv(output_file, index=False)
    print(f"💾 Données sauvegardées: {output_file}")
    
    # Aperçu des données
    print("\n👀 Aperçu des données:")
    print(feder_data[['Annee', 'Budget_FEDER_Total', 'Budget_FEDER_EU', 'Projets_Finances', 'Emplois_Crees']].head())
    
    # Créer l'analyse
    print("\n📈 Création de l'analyse FEDER...")
    analyzer.create_feder_analysis(feder_data)
    
    print(f"\n✅ Analyse FEDER pour {territoire_selectionne} terminée!")
    print(f"📊 Période: {analyzer.start_year}-{analyzer.end_year}")
    print("📦 Données: Budgets, projets, indicateurs socio-économiques")

if __name__ == "__main__":
    main()