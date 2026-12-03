// =============================================================================
//  CADET
//
//  Copyright © 2008-present: The CADET-Core Authors
//            Please see the AUTHORS.md file.
//
//  All rights reserved. This program and the accompanying materials
//  are made available under the terms of the GNU Public License v3.0 (or, at
//  your option, any later version) which accompanies this distribution, and
//  is available at http://www.gnu.org/licenses/gpl.html
// =============================================================================

#include "model/reaction/ReactionModelBase.hpp"
#include "model/ExternalFunctionSupport.hpp"
#include "model/ModelUtils.hpp"
#include "cadet/Exceptions.hpp"
#include "model/Parameters.hpp"
#include "LocalVector.hpp"
#include "SimulationTypes.hpp"
#include "ParamReaderHelper.hpp"
#include "linalg/ActiveDenseMatrix.hpp"
#include "Memory.hpp"

#include "LoggingUtils.hpp"
#include "Logging.hpp"

#include <functional>
#include <algorithm>
#include <unordered_map>
#include <string>
#include <vector>
#include <cmath>

/*<codegen>
{
	"name": "ThermodynamicReactionParamHandler",
	"externalName": "ExtThermodynamicReactionParamHandler",
	"parameters":
		[
			{ "type": "ScalarReactionDependentParameter", "varName": "kFwd", "confName": "THERMO_KFWD"},
			{ "type": "ScalarReactionDependentParameter", "varName": "kEq", "confName": "THERMO_KEQ"}
		]
}
</codegen>*/

/* Parameter description
 ------------------------
 THERMO_KFWD = Forward rate constant per reaction [mol / (m^3 * s)]
 THERMO_KEQ  = Dimensionless equilibrium constant per reaction

 The backward rate constant is never an independent parameter. It is always
 evaluated as k^r = k^f / K, so detailed balance holds by construction and the
 rate law cannot drift away from the equilibrium it is supposed to approach.
 Supply K(T) and k^f(T) already evaluated at the operating temperature; the
 transport solver has no energy balance, so the temperature is a configuration
 value rather than a state variable (see THERMO_TEMPERATURE below).
*/

namespace cadet
{

namespace model
{

inline const char* ThermodynamicReactionParamHandler::identifier() CADET_NOEXCEPT { return "THERMODYNAMIC_REACTION"; }

inline bool ThermodynamicReactionParamHandler::validateConfig(unsigned int nReactions, unsigned int nComp, unsigned int const* nBoundStates)
{
	if ((kFwd().size() < nReactions) || (kEq().size() < nReactions))
		throw InvalidParameterException("THERMO_KFWD and THERMO_KEQ have to have as many elements as there are reactions (" + std::to_string(nReactions) + ")");

	// k^r = k^f / K is evaluated on every residual call, so a non-positive K is
	// rejected here rather than producing a division by zero deep in the solver.
	const std::vector<active>& equilibrium = kEq().get();
	for (unsigned int r = 0; r < nReactions; ++r)
	{
		if (static_cast<double>(equilibrium[r]) <= 0.0)
			throw InvalidParameterException("THERMO_KEQ has to be positive, but element " + std::to_string(r) + " is " + std::to_string(static_cast<double>(equilibrium[r])));
	}

	return true;
}

inline const char* ExtThermodynamicReactionParamHandler::identifier() CADET_NOEXCEPT { return "EXT_THERMODYNAMIC_REACTION"; }

inline bool ExtThermodynamicReactionParamHandler::validateConfig(unsigned int nReactions, unsigned int nComp, unsigned int const* nBoundStates)
{
	return true;
}


namespace
{
	/**
	 * @brief Activity coefficient model selected by THERMO_ACTIVITY_MODEL
	 */
	enum class ActivityModel : int
	{
		Ideal = 0,        //!< gamma_i = 1
		DebyeHueckel = 1, //!< Extended Debye-Hueckel, usable up to about 100 mol/m^3
		Davies = 2        //!< Davies equation, usable up to about 500 mol/m^3
	};

	constexpr double LN10 = 2.302585092994046;
	constexpr double DefaultCRef = 1000.0;   //!< 1 mol/L in mol/m^3
	constexpr double DefaultDebyeHueckelA = 0.509; //!< Water at 25 degC
	constexpr double DefaultDebyeHueckelB = 3.28e9; //!< Water at 25 degC [1/m]
	constexpr double DefaultIonDiameter = 3.0e-10;  //!< [m]

	/**
	 * @brief Registers a matrix-valued parameter (row-major storage) with components as rows
	 */
	inline void registerCompRowMatrix(std::unordered_map<ParameterId, active*>& parameters, UnitOpIdx unitOpIdx,
		ParticleTypeIdx parTypeIdx, const std::string& paramName, cadet::linalg::ActiveDenseMatrix& mat)
	{
		const cadet::StringHash hashName = cadet::hashStringRuntime(paramName);
		cadet::registerParam2DArray(parameters, mat.data(), mat.elements(), [=](bool multi, unsigned int row, unsigned int col)
			{
				return cadet::makeParamId(hashName, unitOpIdx, row, parTypeIdx, cadet::BoundStateIndep, col, cadet::SectionIndep);
			},
			mat.columns()
		);
	}

	inline ActivityModel parseActivityModel(const std::string& name)
	{
		if ((name == "IDEAL") || (name == "NONE"))
			return ActivityModel::Ideal;
		if ((name == "DEBYE_HUECKEL") || (name == "DEBYE_HUCKEL"))
			return ActivityModel::DebyeHueckel;
		if (name == "DAVIES")
			return ActivityModel::Davies;

		throw InvalidParameterException("Unknown THERMO_ACTIVITY_MODEL " + name + " (expected IDEAL, DEBYE_HUECKEL or DAVIES)");
	}

	template <typename T>
	inline T adExp(const T& x) { using std::exp; return exp(x); }

	template <typename T>
	inline T adSqrt(const T& x) { using std::sqrt; return sqrt(x); }

	/**
	 * @brief Evaluates the ionic strength dependent shape function of the activity model
	 * @details Both supported models write @f$ \log_{10} \gamma_i = -A z_i^2 g(I) @f$ and
	 *          differ only in @f$ g @f$. Davies uses @f$ \sqrt{I}/(1+\sqrt{I}) - 0.3 I @f$,
	 *          extended Debye-Hueckel uses @f$ \sqrt{I}/(1+\kappa\sqrt{I}) @f$ with
	 *          @f$ \kappa = B a @f$. The ionic strength is passed on a molar basis.
	 * @param [in] model Activity model
	 * @param [in] ionicStrengthMolar Ionic strength [mol/L]
	 * @param [in] kappa Product of the Debye-Hueckel @f$ B @f$ and the ion diameter
	 * @return Value of @f$ g @f$
	 */
	template <typename T>
	inline T activityShape(ActivityModel model, const T& ionicStrengthMolar, double kappa)
	{
		const T sq = adSqrt(ionicStrengthMolar);
		if (model == ActivityModel::Davies)
			return sq / (1.0 + sq) - 0.3 * ionicStrengthMolar;

		return sq / (1.0 + kappa * sq);
	}

	/**
	 * @brief Derivative of the activity shape function with respect to molar ionic strength
	 * @details Only required for the analytic Jacobian, which is evaluated in double precision.
	 */
	inline double activityShapeDerivative(ActivityModel model, double ionicStrengthMolar, double kappa)
	{
		if (ionicStrengthMolar <= 0.0)
			return 0.0;

		const double sq = std::sqrt(ionicStrengthMolar);
		if (model == ActivityModel::Davies)
		{
			const double den = 1.0 + sq;
			return 1.0 / (2.0 * sq * den * den) - 0.3;
		}

		const double den = 1.0 + kappa * sq;
		return 1.0 / (2.0 * sq * den * den);
	}

	/**
	 * @brief Gradient of a power product with respect to its own factors
	 * @details Fills @p grad with @f$ \partial_{a_k} \prod_i a_i^{e_i} @f$. Zero factors are
	 *          handled the same way as in the mass action law model: a vanishing factor with
	 *          unit exponent still contributes a finite derivative, a higher exponent does not.
	 * @param [out] grad Gradient, of size @p nStates
	 * @param [in] r Index of the reaction
	 * @param [in] nStates Number of states
	 * @param [in] exponents Matrix of exponents
	 * @param [in] a Factors of the product (activities)
	 */
	inline void powerProductGradient(double* grad, unsigned int r, unsigned int nStates,
		const cadet::linalg::ActiveDenseMatrix& exponents, double const* a)
	{
		for (unsigned int c = 0; c < nStates; ++c)
			grad[c] = (exponents.native(c, r) != 0.0) ? 1.0 : 0.0;

		for (unsigned int c = 0; c < nStates; ++c)
		{
			if (exponents.native(c, r) == 0.0)
				continue;

			const double e = static_cast<double>(exponents.native(c, r));
			const double v = (a[c] > 0.0) ? std::pow(a[c], e) : 0.0;

			for (unsigned int j = 0; j < c; ++j)
				grad[j] *= v;

			if (a[c] > 0.0)
				grad[c] *= e * std::pow(a[c], e - 1.0);
			else if (e == 1.0)
				grad[c] *= 1.0;
			else
				grad[c] *= 0.0;

			for (unsigned int j = c + 1; j < nStates; ++j)
				grad[j] *= v;
		}
	}

	/**
	 * @brief Evaluates a power product, guarding against zero factors
	 */
	template <typename ProductType, typename FactorType>
	inline ProductType powerProduct(unsigned int r, unsigned int nStates,
		const cadet::linalg::ActiveDenseMatrix& exponents, FactorType const* a)
	{
		ProductType result = 1.0;
		for (unsigned int c = 0; c < nStates; ++c)
		{
			if (exponents.native(c, r) == 0.0)
				continue;

			const double e = static_cast<double>(exponents.native(c, r));
			if (static_cast<double>(a[c]) > 0.0)
				result *= pow(static_cast<ProductType>(a[c]), static_cast<ProductType>(e));
			else if (e == 1.0)
				result *= static_cast<ProductType>(a[c]);
			else
				return ProductType(0.0);
		}
		return result;
	}
}


/**
 * @brief Thermodynamically consistent reaction model with activity corrections
 * @details Realizes the reaction flux
 *          @f[ \varphi_j = k^f_j \prod_i a_i^{e^f_{ij}} - \frac{k^f_j}{K_j} \prod_i a_i^{e^r_{ij}} @f]
 *          with activities @f$ a_i = \gamma_i c_i / c^\circ_i @f$. Two properties distinguish
 *          it from the mass action law model:
 *
 *          - The backward rate constant is not an independent parameter. Tying it to
 *            @f$ k^f/K @f$ makes detailed balance structural, so no parameter combination
 *            can describe a reaction that relaxes towards the wrong equilibrium.
 *          - The activity coefficients follow the local composition through the ionic
 *            strength @f$ I = I_{bg} + \tfrac12 \sum_i c_i z_i^2 @f$, which is what lets a
 *            reaction respond to a salt gradient travelling through the column.
 *
 *          Reactions marked rapid (@c IS_KINETIC = 0) contribute the algebraic constraint
 *          @f$ \prod_i a_i^{e^f_i} - K^{-1} \prod_i a_i^{e^r_i} = 0 @f$ instead of a rate,
 *          and are closed by the conserved moiety reformulation of the hosting model.
 */
template <class ParamHandler_t>
class ThermodynamicReactionBase : public DynamicReactionModelBase
{
public:

	ThermodynamicReactionBase() : _activityModel(ActivityModel::Ideal), _dhA(DefaultDebyeHueckelA),
		_dhKappa(DefaultDebyeHueckelB * DefaultIonDiameter), _ionicStrengthBg(0.0), _temperature(298.15) { }

	virtual ~ThermodynamicReactionBase() CADET_NOEXCEPT { }

	static const char* identifier() { return ParamHandler_t::identifier(); }
	virtual const char* name() const CADET_NOEXCEPT { return ParamHandler_t::identifier(); }

	virtual void setExternalFunctions(IExternalFunction** extFuns, unsigned int size) { _paramHandler.setExternalFunctions(extFuns, size); }
	virtual bool dependsOnTime() const CADET_NOEXCEPT { return ParamHandler_t::dependsOnTime(); }
	virtual bool requiresWorkspace() const CADET_NOEXCEPT { return true; }

	virtual unsigned int workspaceSize(unsigned int nComp, unsigned int totalNumBoundStates, unsigned int const* nBoundStates) const CADET_NOEXCEPT
	{
		const unsigned int nStates = nComp + totalNumBoundStates;
		// Fluxes, plus activity coefficients and activities, plus the double precision
		// scratch the analytic Jacobian needs for two power product gradients.
		return _paramHandler.cacheSize(maxNumReactions(), nComp, totalNumBoundStates)
			+ maxNumReactions() * sizeof(active)
			+ 2 * nStates * sizeof(active)
			+ 6 * nStates * sizeof(double);
	}

	virtual bool configureModelDiscretization(IParameterProvider& paramProvider, unsigned int nComp, unsigned int const* nBound, unsigned int const* boundOffset)
	{
		DynamicReactionModelBase::configureModelDiscretization(paramProvider, nComp, nBound, boundOffset);

		if (!paramProvider.exists("THERMO_STOICHIOMETRY"))
			throw InvalidParameterException("Field THERMO_STOICHIOMETRY is required by " + std::string(identifier()));

		const std::size_t numElements = paramProvider.numElements("THERMO_STOICHIOMETRY");
		if ((numElements == 0) || (numElements % nComp != 0))
			throw InvalidParameterException("Size of field THERMO_STOICHIOMETRY must be a positive multiple of NCOMP (" + std::to_string(nComp) + ")");

		const unsigned int nReactions = numElements / nComp;
		_stoichiometry.resize(nComp, nReactions);
		_expFwd.resize(nComp, nReactions);
		_expBwd.resize(nComp, nReactions);

		return true;
	}

	virtual unsigned int numReactions() const CADET_NOEXCEPT { return _stoichiometry.columns(); }
	virtual unsigned int numReactionsLiquid() const CADET_NOEXCEPT { return 0; }
	virtual unsigned int numReactionsCombined() const CADET_NOEXCEPT { return 0; }

	virtual bool supportsConservedMoieties() const CADET_NOEXCEPT { return true; }

	virtual double getStoichiometry(unsigned int component, unsigned int reaction) const CADET_NOEXCEPT
	{
		return static_cast<double>(_stoichiometry.native(component, reaction));
	}

	CADET_DYNAMICREACTIONMODEL_BOILERPLATE

protected:
	ParamHandler_t _paramHandler; //!< Handles parameters and their dependence on external functions

	linalg::ActiveDenseMatrix _stoichiometry;
	linalg::ActiveDenseMatrix _expFwd;
	linalg::ActiveDenseMatrix _expBwd;

	std::vector<double> _charge; //!< Charge number of each component
	std::vector<double> _cRef;   //!< Reference concentration of each component [mol/m^3]

	ActivityModel _activityModel;
	double _dhA;             //!< Debye-Hueckel A parameter
	double _dhKappa;         //!< Product of the Debye-Hueckel B parameter and the ion diameter
	double _ionicStrengthBg; //!< Background ionic strength [mol/m^3]
	double _temperature;     //!< Operating temperature [K], used to report activity model validity

	inline int maxNumReactions() const CADET_NOEXCEPT { return _stoichiometry.columns(); }

	virtual bool configureImpl(IParameterProvider& paramProvider, UnitOpIdx unitOpIdx, ParticleTypeIdx parTypeIdx)
	{
		_paramHandler.configure(paramProvider, maxNumReactions(), _nComp, _nBoundStates);
		_paramHandler.registerParameters(_parameters, unitOpIdx, parTypeIdx, _nComp, _nBoundStates);

		readMatrix(paramProvider, "THERMO_STOICHIOMETRY", _stoichiometry);
		registerCompRowMatrix(_parameters, unitOpIdx, parTypeIdx, "THERMO_STOICHIOMETRY", _stoichiometry);

		// Elementary kinetics are the default: a reactant enters the forward rate with its
		// own stoichiometric coefficient, a product enters the backward rate with its own.
		readExponentsOrDefault(paramProvider, "THERMO_EXPONENTS_FWD", _expFwd, true);
		registerCompRowMatrix(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_FWD", _expFwd);

		readExponentsOrDefault(paramProvider, "THERMO_EXPONENTS_BWD", _expBwd, false);
		registerCompRowMatrix(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_BWD", _expBwd);

		_charge = readComponentArrayOrDefault(paramProvider, "THERMO_CHARGE", 0.0);
		_cRef = readComponentArrayOrDefault(paramProvider, "THERMO_CREF", DefaultCRef);

		for (int c = 0; c < _nComp; ++c)
		{
			if (_cRef[c] <= 0.0)
				throw InvalidParameterException("THERMO_CREF has to be positive, but element " + std::to_string(c) + " is " + std::to_string(_cRef[c]));
		}

		_activityModel = paramProvider.exists("THERMO_ACTIVITY_MODEL")
			? parseActivityModel(paramProvider.getString("THERMO_ACTIVITY_MODEL"))
			: ActivityModel::Ideal;

		_ionicStrengthBg = paramProvider.exists("THERMO_IONIC_STRENGTH_BG")
			? paramProvider.getDouble("THERMO_IONIC_STRENGTH_BG") : 0.0;
		if (_ionicStrengthBg < 0.0)
			throw InvalidParameterException("THERMO_IONIC_STRENGTH_BG has to be non-negative, but is " + std::to_string(_ionicStrengthBg));

		_temperature = paramProvider.exists("THERMO_TEMPERATURE")
			? paramProvider.getDouble("THERMO_TEMPERATURE") : 298.15;
		if (_temperature <= 0.0)
			throw InvalidParameterException("THERMO_TEMPERATURE has to be positive, but is " + std::to_string(_temperature));

		_dhA = paramProvider.exists("THERMO_DH_A") ? paramProvider.getDouble("THERMO_DH_A") : DefaultDebyeHueckelA;
		const double dhB = paramProvider.exists("THERMO_DH_B") ? paramProvider.getDouble("THERMO_DH_B") : DefaultDebyeHueckelB;
		const double ionDiameter = paramProvider.exists("THERMO_DH_A_ION") ? paramProvider.getDouble("THERMO_DH_A_ION") : DefaultIonDiameter;
		_dhKappa = dhB * ionDiameter;

		if (_activityModel != ActivityModel::Ideal)
		{
			const bool chargedSpeciesPresent = std::any_of(_charge.begin(), _charge.end(),
				[](double z) { return z != 0.0; });
			if (!chargedSpeciesPresent)
				LOG(Warning) << identifier() << ": an activity model is selected but THERMO_CHARGE is zero for every "
					"component, so the activity coefficients stay at unity. Set the charge numbers to enable the correction.";

			// The default A and B hold for water at 25 degC. Away from that the coefficients
			// themselves shift, which this model does not track.
			if (!paramProvider.exists("THERMO_DH_A") && (std::abs(_temperature - 298.15) > 5.0))
				LOG(Warning) << identifier() << ": THERMO_TEMPERATURE is " << _temperature << " K but the default "
					"Debye-Hueckel coefficient is the 25 degC value for water. Supply THERMO_DH_A for this temperature.";
		}

		return true;
	}

	void readMatrix(IParameterProvider& paramProvider, const std::string& name, linalg::ActiveDenseMatrix& mat) const
	{
		const std::vector<double> values = paramProvider.getDoubleArray(name);
		if (static_cast<int>(values.size()) != mat.elements())
			throw InvalidParameterException(name + " has changed size (expected " + std::to_string(mat.elements()) + " elements)");

		std::copy(values.begin(), values.end(), mat.data());
	}

	/**
	 * @brief Reads a reaction order matrix, defaulting to elementary kinetics
	 * @param [in] reactants @c true to default to the reactant side, @c false for the product side
	 */
	void readExponentsOrDefault(IParameterProvider& paramProvider, const std::string& name,
		linalg::ActiveDenseMatrix& mat, bool reactants) const
	{
		if (paramProvider.exists(name))
		{
			const std::vector<double> values = paramProvider.getDoubleArray(name);
			if (static_cast<int>(values.size()) != _stoichiometry.elements())
				throw InvalidParameterException("Expected " + name + " and THERMO_STOICHIOMETRY to be of the same size (" + std::to_string(_stoichiometry.elements()) + ")");

			if (std::any_of(values.begin(), values.end(), [](double v) { return v < 0.0; }))
				throw InvalidParameterException(name + " has to be non-negative");

			std::copy(values.begin(), values.end(), mat.data());
			return;
		}

		const double sign = reactants ? -1.0 : 1.0;
		std::transform(_stoichiometry.data(), _stoichiometry.data() + _stoichiometry.elements(), mat.data(),
			[sign](const active& v) { return std::max(0.0, sign * static_cast<double>(v)); });
	}

	std::vector<double> readComponentArrayOrDefault(IParameterProvider& paramProvider, const std::string& name, double defaultValue) const
	{
		if (!paramProvider.exists(name))
			return std::vector<double>(_nComp, defaultValue);

		std::vector<double> values = paramProvider.getDoubleArray(name);
		if (static_cast<int>(values.size()) != _nComp)
			throw InvalidParameterException("Expected " + name + " to have NCOMP (" + std::to_string(_nComp) + ") elements");

		return values;
	}

	/**
	 * @brief Computes activity coefficients and activities for one cell
	 * @details Writes @f$ \gamma_i @f$ and @f$ a_i = \gamma_i c_i / c^\circ_i @f$. The ionic
	 *          strength is formed once from the whole local composition, so every reaction in
	 *          the cell sees the same @f$ I @f$.
	 */
	template <typename ValueType, typename StateType>
	void computeActivities(unsigned int nStates, StateType const* y, ValueType* gamma, ValueType* activity) const
	{
		if (_activityModel == ActivityModel::Ideal)
		{
			for (unsigned int c = 0; c < nStates; ++c)
			{
				gamma[c] = 1.0;
				activity[c] = static_cast<ValueType>(y[c]) / _cRef[c];
			}
			return;
		}

		ValueType ionicStrength = ValueType(_ionicStrengthBg);
		for (unsigned int c = 0; c < nStates; ++c)
		{
			if (_charge[c] != 0.0)
				ionicStrength += 0.5 * _charge[c] * _charge[c] * static_cast<ValueType>(y[c]);
		}

		// Debye-Hueckel and Davies are both formulated on a molar ionic strength
		const ValueType shape = activityShape<ValueType>(_activityModel, ionicStrength / 1000.0, _dhKappa);

		for (unsigned int c = 0; c < nStates; ++c)
		{
			if (_charge[c] == 0.0)
				gamma[c] = 1.0;
			else
				gamma[c] = adExp(-LN10 * _dhA * _charge[c] * _charge[c] * shape);

			activity[c] = gamma[c] * static_cast<ValueType>(y[c]) / _cRef[c];
		}
	}

	/**
	 * @brief Computes the net flux of one reaction from its activities
	 */
	template <typename FluxType, typename ActivityType, typename ParamsHandle>
	FluxType reactionFlux(unsigned int r, unsigned int nStates, ActivityType const* activity, const ParamsHandle& p) const
	{
		const FluxType kFwd = static_cast<FluxType>(p->kFwd[r]);
		const FluxType kBwd = kFwd / static_cast<FluxType>(p->kEq[r]);

		const FluxType fwd = powerProduct<FluxType>(r, nStates, _expFwd, activity);
		const FluxType bwd = powerProduct<FluxType>(r, nStates, _expBwd, activity);

		return kFwd * fwd - kBwd * bwd;
	}

	template <typename StateType, typename ResidualType, typename ParamType, typename FactorType>
	int residualFluxImpl(double t, unsigned int secIdx, const ColumnPosition& colPos,
		const unsigned int nStates, StateType const* y, ResidualType* res, const FactorType& factor, LinearBufferAllocator workSpace) const
	{
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		typedef typename DoubleActivePromoter<StateType, ParamType>::type flux_t;

		BufferedArray<flux_t> fluxes = workSpace.array<flux_t>(maxNumReactions());
		BufferedArray<flux_t> gamma = workSpace.array<flux_t>(nStates);
		BufferedArray<flux_t> activity = workSpace.array<flux_t>(nStates);

		computeActivities<flux_t>(nStates, y, static_cast<flux_t*>(gamma), static_cast<flux_t*>(activity));

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (_reactionQuasistationarity[r])
			{
				fluxes[r] = 0.0;
				continue;
			}

			fluxes[r] = reactionFlux<flux_t>(r, nStates, static_cast<flux_t*>(activity), p);
		}

		_stoichiometry.multiplyVector(static_cast<flux_t*>(fluxes), factor, res);

		return 0;
	}

	/**
	 * @brief Gradient of one reaction flux with respect to the cell concentrations
	 * @details The activity of every species depends on the concentration of every charged
	 *          species through the ionic strength, so the gradient carries two contributions:
	 *          @f[ \frac{\partial \varphi}{\partial c_k}
	 *              = k \left[ \frac{\partial P}{\partial a_k}\frac{\gamma_k}{c^\circ_k}
	 *              + \frac{z_k^2}{2} P \sum_i e_i \frac{\partial \ln \gamma_i}{\partial I} \right] @f]
	 *          The first term is the direct dependence, the second is the activity coupling that
	 *          an ideal model does not have.
	 */
	void fluxGradient(double* grad, unsigned int r, unsigned int nStates, double const* activity,
		double const* gamma, double dShape, double kFwd, double kBwd, double* scratch) const
	{
		double* const gradFwd = scratch;
		double* const gradBwd = scratch + nStates;

		powerProductGradient(gradFwd, r, nStates, _expFwd, activity);
		powerProductGradient(gradBwd, r, nStates, _expBwd, activity);

		const double prodFwd = powerProduct<double>(r, nStates, _expFwd, activity);
		const double prodBwd = powerProduct<double>(r, nStates, _expBwd, activity);

		// Sum_i e_i * dln(gamma_i)/dI, which factorises into the exponent weighted charge
		// squares because every species shares the same shape function.
		double chargeWeightFwd = 0.0;
		double chargeWeightBwd = 0.0;
		for (unsigned int c = 0; c < nStates; ++c)
		{
			const double z2 = _charge[c] * _charge[c];
			chargeWeightFwd += static_cast<double>(_expFwd.native(c, r)) * z2;
			chargeWeightBwd += static_cast<double>(_expBwd.native(c, r)) * z2;
		}

		// dln(gamma_i)/dI = -ln(10) * A * z_i^2 * g'(I_M) / 1000, with I in mol/m^3
		const double dLnGammaFactor = -LN10 * _dhA * dShape / 1000.0;
		const double couplingFwd = prodFwd * dLnGammaFactor * chargeWeightFwd;
		const double couplingBwd = prodBwd * dLnGammaFactor * chargeWeightBwd;

		for (unsigned int c = 0; c < nStates; ++c)
		{
			const double dActivity = gamma[c] / _cRef[c];
			const double halfZ2 = 0.5 * _charge[c] * _charge[c];

			const double dFwd = gradFwd[c] * dActivity + halfZ2 * couplingFwd;
			const double dBwd = gradBwd[c] * dActivity + halfZ2 * couplingBwd;

			grad[c] = kFwd * dFwd - kBwd * dBwd;
		}
	}

	/**
	 * @brief Prepares the double precision activity state the Jacobian routines share
	 */
	void prepareJacobianState(unsigned int nStates, double const* y, double* gamma, double* activity,
		double& dShape) const
	{
		computeActivities<double>(nStates, y, gamma, activity);

		dShape = 0.0;
		if (_activityModel == ActivityModel::Ideal)
			return;

		double ionicStrength = _ionicStrengthBg;
		for (unsigned int c = 0; c < nStates; ++c)
			ionicStrength += 0.5 * _charge[c] * _charge[c] * y[c];

		dShape = activityShapeDerivative(_activityModel, ionicStrength / 1000.0, _dhKappa);
	}

	template <typename RowIterator>
	void jacobianFluxImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, const unsigned int nStates,
		double const* y, double factor, const RowIterator& jac, LinearBufferAllocator workSpace) const
	{
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<double> buffer = workSpace.array<double>(5 * nStates);
		double* const gamma = static_cast<double*>(buffer);
		double* const activity = gamma + nStates;
		double* const grad = activity + nStates;
		double* const scratch = grad + nStates;

		double dShape = 0.0;
		prepareJacobianState(nStates, y, gamma, activity, dShape);

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (_reactionQuasistationarity[r])
				continue;

			const double kFwd = static_cast<double>(p->kFwd[r]);
			const double kBwd = kFwd / static_cast<double>(p->kEq[r]);

			fluxGradient(grad, r, nStates, activity, gamma, dShape, kFwd, kBwd, scratch);

			RowIterator curJac = jac;
			for (unsigned int row = 0; row < nStates; ++row, ++curJac)
			{
				const double colFactor = static_cast<double>(_stoichiometry.native(row, r)) * factor;
				if (colFactor == 0.0)
					continue;

				for (unsigned int col = 0; col < nStates; ++col)
					curJac[static_cast<int>(col) - static_cast<int>(row)] += colFactor * grad[col];
			}
		}
	}

	template <typename StateType, typename ResidualType, typename ParamType>
	int residualCombinedImpl(double t, unsigned int secIdx, const ColumnPosition& colPos,
		StateType const* yLiquid, StateType const* ySolid, ResidualType* resLiquid, ResidualType* resSolid,
		double factor, LinearBufferAllocator workSpace) const
	{
		return 0;
	}

	template <typename RowIteratorLiquid, typename RowIteratorSolid>
	void jacobianCombinedImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, double const* yLiquid,
		double const* ySolid, double factor, const RowIteratorLiquid& jacLiquid, const RowIteratorSolid& jacSolid,
		LinearBufferAllocator workSpace) const
	{
	}

	/**
	 * @brief Residual of the rapid equilibrium constraint
	 * @details A quasi-stationary reaction contributes @f$ Q(a) - K = 0 @f$ in the scaled form
	 *          @f$ \prod a^{e^f} - K^{-1}\prod a^{e^r} @f$ rather than a rate. The forward rate
	 *          constant drops out, so the constraint holds regardless of how fast the reaction is.
	 */
	template <typename StateType, typename ResidualType, typename ParamType>
	int residualEquilibriumImpl(double t, unsigned int secIdx, const ColumnPosition& colPos,
		const unsigned int nStates, StateType const* y, ResidualType* res, unsigned int& eqIdx,
		LinearBufferAllocator workSpace) const
	{
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<ResidualType> gamma = workSpace.array<ResidualType>(nStates);
		BufferedArray<ResidualType> activity = workSpace.array<ResidualType>(nStates);

		computeActivities<ResidualType>(nStates, y, static_cast<ResidualType*>(gamma), static_cast<ResidualType*>(activity));

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (!_reactionQuasistationarity[r])
				continue;

			ResidualType const* const a = static_cast<ResidualType*>(activity);
			const ResidualType fwd = powerProduct<ResidualType>(r, nStates, _expFwd, a);
			const ResidualType bwd = powerProduct<ResidualType>(r, nStates, _expBwd, a);

			res[eqIdx] = fwd - bwd / static_cast<ResidualType>(p->kEq[r]);
			++eqIdx;
		}

		return 0;
	}

	template <typename RowIterator>
	void jacobianEquilibriumImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, const unsigned int nStates,
		double const* y, unsigned int& eqIdx, unsigned int eqRowOffset, const RowIterator& jac,
		LinearBufferAllocator workSpace) const
	{
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<double> buffer = workSpace.array<double>(5 * nStates);
		double* const gamma = static_cast<double*>(buffer);
		double* const activity = gamma + nStates;
		double* const grad = activity + nStates;
		double* const scratch = grad + nStates;

		double dShape = 0.0;
		prepareJacobianState(nStates, y, gamma, activity, dShape);

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (!_reactionQuasistationarity[r])
				continue;

			// The constraint is the flux scaled by 1/k^f, so the same gradient applies with
			// a unit forward and an inverse equilibrium coefficient.
			fluxGradient(grad, r, nStates, activity, gamma, dShape,
				1.0, 1.0 / static_cast<double>(p->kEq[r]), scratch);

			RowIterator curJac = jac + eqIdx;
			const unsigned int row = eqRowOffset + eqIdx;
			for (unsigned int col = 0; col < nStates; ++col)
				curJac[static_cast<int>(col) - static_cast<int>(row)] += grad[col];

			++eqIdx;
		}
	}
};

typedef ThermodynamicReactionBase<ThermodynamicReactionParamHandler> ThermodynamicReaction;
typedef ThermodynamicReactionBase<ExtThermodynamicReactionParamHandler> ExternalThermodynamicReaction;

namespace reaction
{
	void registerThermodynamicReaction(std::unordered_map<std::string, std::function<model::IDynamicReactionModel*()>>& reactions)
	{
		reactions[ThermodynamicReaction::identifier()] = []() { return new ThermodynamicReaction(); };
		reactions[ExternalThermodynamicReaction::identifier()] = []() { return new ExternalThermodynamicReaction(); };
	}
}  // namespace reaction

}  // namespace model

}  // namespace cadet
