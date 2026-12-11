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
#include <type_traits>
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
 value rather than a state variable (see THERMO_TEMPERATURE below). For a
 temperature that changes from one section to the next, give one value per
 reaction in each section, section by section.
*/

namespace cadet
{

namespace model
{

inline const char* ThermodynamicReactionParamHandler::identifier() CADET_NOEXCEPT { return "THERMODYNAMIC_REACTION"; }

inline bool ThermodynamicReactionParamHandler::validateConfig(unsigned int nReactions, unsigned int nComp, unsigned int const* nBoundStates)
{
	// One value per reaction, or one per reaction in each section, section by section
	const auto requireReactionSlices = [nReactions](const std::string& name, std::size_t size)
	{
		if ((size == 0) || (size % nReactions != 0))
			throw InvalidParameterException(name + " has to have one element per reaction (" + std::to_string(nReactions)
				+ "), or one per reaction in each section, but has " + std::to_string(size));
	};
	requireReactionSlices("THERMO_KFWD", kFwd().size());
	requireReactionSlices("THERMO_KEQ", kEq().size());

	// k^r = k^f / K is evaluated on every residual call, so a non-positive K is
	// rejected here rather than producing a division by zero deep in the solver.
	const std::vector<active>& equilibrium = kEq().get();
	for (std::size_t i = 0; i < equilibrium.size(); ++i)
	{
		if (static_cast<double>(equilibrium[i]) <= 0.0)
			throw InvalidParameterException("THERMO_KEQ has to be positive, but element " + std::to_string(i) + " is " + std::to_string(static_cast<double>(equilibrium[i])));
	}

	return true;
}

inline const char* ExtThermodynamicReactionParamHandler::identifier() CADET_NOEXCEPT { return "EXT_THERMODYNAMIC_REACTION"; }

inline bool ExtThermodynamicReactionParamHandler::validateConfig(unsigned int nReactions, unsigned int nComp, unsigned int const* nBoundStates)
{
	// The external function varies these over time, so they take no values per section. The
	// handler evaluates every element into a cache that holds one per reaction.
	if ((kFwd().size() != nReactions) || (kEq().size() != nReactions) || !kFwd().allSameSize() || !kEq().allSameSize())
		throw InvalidParameterException("EXT_THERMO_KFWD and EXT_THERMO_KEQ, and their _T, _TT and _TTT coefficients, have to have one element per reaction ("
			+ std::to_string(nReactions) + ")");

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
		Davies = 2,       //!< Davies equation, usable up to about 500 mol/m^3
		SIT = 3           //!< Specific ion interaction theory, usable up to about 3500 mol/m^3
	};

	constexpr double LN10 = 2.302585092994046;
	constexpr double DefaultCRef = 1000.0;   //!< 1 mol/L in mol/m^3
	constexpr double DefaultDebyeHueckelA = 0.509; //!< Water at 25 degC
	constexpr double DefaultDebyeHueckelB = 3.28e9; //!< Water at 25 degC [1/m]
	constexpr double DefaultIonDiameter = 3.0e-10;  //!< [m]
	constexpr double DefaultSitBa = 1.5; //!< B a of the SIT Debye-Hueckel term [(kg/mol)^(1/2)]

	/**
	 * @brief Registers rows of a matrix-valued parameter (row-major storage) with components as rows
	 * @param [in] rows First element of the first row
	 * @param [in] nRows Number of rows, one per component
	 * @param [in] nCols Number of columns, one per reaction
	 */
	inline void registerCompRows(std::unordered_map<ParameterId, active*>& parameters, UnitOpIdx unitOpIdx,
		ParticleTypeIdx parTypeIdx, const std::string& paramName, active* rows, unsigned int nRows, unsigned int nCols)
	{
		const cadet::StringHash hashName = cadet::hashStringRuntime(paramName);
		cadet::registerParam2DArray(parameters, rows, nRows * nCols, [=](bool multi, unsigned int row, unsigned int col)
			{
				return cadet::makeParamId(hashName, unitOpIdx, row, parTypeIdx, cadet::BoundStateIndep, col, cadet::SectionIndep);
			},
			nCols
		);
	}

	/**
	 * @brief Registers rows of a matrix-valued parameter (row-major storage) with bound states as rows
	 * @details The rows run over the bound states of one component after the other, so a component
	 *          without bound states has no row.
	 * @param [in] rows First element of the first row
	 * @param [in] nCols Number of columns, one per reaction
	 * @param [in] nComp Number of components
	 * @param [in] nBound Number of bound states of each component
	 */
	inline void registerBoundStateRows(std::unordered_map<ParameterId, active*>& parameters, UnitOpIdx unitOpIdx,
		ParticleTypeIdx parTypeIdx, const std::string& paramName, active* rows, unsigned int nCols,
		unsigned int nComp, unsigned int const* nBound)
	{
		std::vector<unsigned int> rowComp;
		std::vector<unsigned int> rowBound;
		for (unsigned int comp = 0; comp < nComp; ++comp)
		{
			for (unsigned int bnd = 0; bnd < nBound[comp]; ++bnd)
			{
				rowComp.push_back(comp);
				rowBound.push_back(bnd);
			}
		}

		const cadet::StringHash hashName = cadet::hashStringRuntime(paramName);
		cadet::registerParam2DArray(parameters, rows, static_cast<unsigned int>(rowComp.size()) * nCols, [&](bool multi, unsigned int row, unsigned int col)
			{
				return cadet::makeParamId(hashName, unitOpIdx, rowComp[row], parTypeIdx, rowBound[row], col, cadet::SectionIndep);
			},
			nCols
		);
	}

	/**
	 * @brief Registers a reaction dependent parameter given for each section by reaction and section
	 * @details The parameter handler registers every element as a reaction of its own, which holds
	 *          for one value per reaction. With one per reaction in each section, section by section,
	 *          element @f$ s n_{reac} + r @f$ is reaction @f$ r @f$ in section @f$ s @f$.
	 * @param [in] values Values of the parameter, one per reaction or one per reaction in each section
	 * @param [in] nReactions Number of reactions
	 */
	inline void registerReactionSectionParam(std::unordered_map<ParameterId, active*>& parameters, UnitOpIdx unitOpIdx,
		ParticleTypeIdx parTypeIdx, const std::string& paramName, std::vector<active>& values, unsigned int nReactions)
	{
		if (values.size() <= nReactions)
			return;

		const cadet::StringHash hashName = cadet::hashStringRuntime(paramName);
		for (unsigned int i = 0; i < values.size(); ++i)
			parameters.erase(cadet::makeParamId(hashName, unitOpIdx, cadet::CompIndep, parTypeIdx, cadet::BoundStateIndep, i, cadet::SectionIndep));

		cadet::registerParam2DArray(parameters, values, [=](bool multi, unsigned int sec, unsigned int r)
			{
				return cadet::makeParamId(hashName, unitOpIdx, cadet::CompIndep, parTypeIdx, cadet::BoundStateIndep, r, sec);
			},
			nReactions
		);
	}

	/**
	 * @brief Reads a field that holds one value for all sections or one for each
	 * @param [in] defaultValue Value for all sections if the field is not given
	 */
	inline std::vector<double> readSectionValues(IParameterProvider& paramProvider, const std::string& name, double defaultValue)
	{
		if (!paramProvider.exists(name))
			return std::vector<double>(1, defaultValue);

		std::vector<double> values = paramProvider.getDoubleArray(name);
		if (values.empty())
			throw InvalidParameterException(name + " has to hold one value for all sections, or one for each, but is empty");

		return values;
	}

	inline ActivityModel parseActivityModel(const std::string& name)
	{
		if ((name == "IDEAL") || (name == "NONE"))
			return ActivityModel::Ideal;
		if ((name == "DEBYE_HUECKEL") || (name == "DEBYE_HUCKEL"))
			return ActivityModel::DebyeHueckel;
		if (name == "DAVIES")
			return ActivityModel::Davies;
		if (name == "SIT")
			return ActivityModel::SIT;

		throw InvalidParameterException("Unknown THERMO_ACTIVITY_MODEL " + name + " (expected IDEAL, DEBYE_HUECKEL, DAVIES or SIT)");
	}

	template <typename T>
	inline T adExp(const T& x) { using std::exp; return exp(x); }

	template <typename T>
	inline T adSqrt(const T& x) { using std::sqrt; return sqrt(x); }

	/**
	 * @brief Evaluates the ionic strength dependent shape function of the activity model
	 * @details The supported models write @f$ \log_{10} \gamma_i = -A z_i^2 g(I) @f$, which SIT
	 *          extends by its interaction sum, and differ in @f$ g @f$. Davies uses
	 *          @f$ \sqrt{I}/(1+\sqrt{I}) - 0.3 I @f$, extended Debye-Hueckel and SIT use
	 *          @f$ \sqrt{I}/(1+\kappa\sqrt{I}) @f$ with @f$ \kappa = B a @f$, which SIT sets
	 *          to 1.5. The ionic strength is passed on a molar basis.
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
 *            reaction respond to a salt gradient travelling through the column. SIT adds
 *            @f$ \sum_k \varepsilon_{ik} c_k / 1000 @f$ to @f$ \log_{10} \gamma_i @f$, the
 *            interaction of each ion with those of opposite charge, which holds the
 *            coefficients to a few mol/L of salt.
 *
 *          Reactions marked rapid (@c IS_KINETIC = 0) contribute the algebraic constraint
 *          @f$ \prod_i a_i^{e^f_i} - K^{-1} \prod_i a_i^{e^r_i} = 0 @f$ instead of a rate,
 *          and are closed by the conserved moiety reformulation of the hosting model.
 *
 *          A reaction acts on the liquid (@c THERMO_STOICHIOMETRY), on the bound states of a
 *          particle type (@c THERMO_STOICHIOMETRY_SOLID), or on both at once. Bound states take
 *          ideal activities @f$ a_j = q_j / q^\circ_j @f$, as the activity models describe ions in
 *          solution. Across the phases the rate is per volume of liquid and a bound state receives
 *          @f$ \beta \nu_j \varphi @f$, with @f$ \beta @f$ the liquid volume per solid volume
 *          (@c THERMO_PHASE_RATIO), so that what one phase loses the other gains. Rapid
 *          equilibrium is available in the liquid only, as the hosting models implement it there.
 *
 *          K, k^f and the Debye-Hueckel coefficients hold for every section of the simulation or
 *          are given for each, so that a run can follow a temperature that changes from one
 *          section to the next. Each evaluation takes the values of the section it is called in.
 *
 *          Internally the rows of the stoichiometric and exponent matrices run over the states
 *          the reaction acts on: the components of the liquid, if any, followed by the bound
 *          states, if any.
 */
template <class ParamHandler_t>
class ThermodynamicReactionBase : public DynamicReactionModelBase
{
public:

	ThermodynamicReactionBase() : _nLiquidRows(0), _nSolidRows(0), _phaseRatio(1.0), _activityModel(ActivityModel::Ideal),
		_dhA(1, DefaultDebyeHueckelA), _dhKappa(1, DefaultDebyeHueckelB * DefaultIonDiameter), _ionicStrengthBg(0.0), _nSections(1) { }

	virtual ~ThermodynamicReactionBase() CADET_NOEXCEPT { }

	static const char* identifier() { return ParamHandler_t::identifier(); }
	virtual const char* name() const CADET_NOEXCEPT { return ParamHandler_t::identifier(); }

	virtual void setExternalFunctions(IExternalFunction** extFuns, unsigned int size) { _paramHandler.setExternalFunctions(extFuns, size); }
	virtual bool dependsOnTime() const CADET_NOEXCEPT { return ParamHandler_t::dependsOnTime(); }
	virtual bool requiresWorkspace() const CADET_NOEXCEPT { return true; }

	virtual unsigned int workspaceSize(unsigned int nComp, unsigned int totalNumBoundStates, unsigned int const* nBoundStates) const CADET_NOEXCEPT
	{
		const unsigned int nStates = nComp + totalNumBoundStates;
		// The residual needs the fluxes, and the state, activity coefficients and activities of
		// every state. The analytic Jacobian needs the same three in double precision, the
		// gradient and the scratch of two power product gradients. Every array may need up to
		// its alignment in padding.
		return _paramHandler.cacheSize(maxNumReactions(), nComp, totalNumBoundStates)
			+ maxNumReactions() * sizeof(active) + 3 * nStates * sizeof(active) + 4 * alignof(active)
			+ 6 * nStates * sizeof(double) + alignof(double);
	}

	virtual bool configureModelDiscretization(IParameterProvider& paramProvider, unsigned int nComp, unsigned int const* nBound, unsigned int const* boundOffset)
	{
		DynamicReactionModelBase::configureModelDiscretization(paramProvider, nComp, nBound, boundOffset);

		const bool liquid = paramProvider.exists("THERMO_STOICHIOMETRY");
		const bool solid = paramProvider.exists("THERMO_STOICHIOMETRY_SOLID");
		if (!liquid && !solid)
			throw InvalidParameterException("Field THERMO_STOICHIOMETRY or THERMO_STOICHIOMETRY_SOLID is required by " + std::string(identifier()));

		unsigned int nReactions = 0;
		if (liquid)
		{
			const std::size_t numElements = paramProvider.numElements("THERMO_STOICHIOMETRY");
			if ((numElements == 0) || (numElements % nComp != 0))
				throw InvalidParameterException("Size of field THERMO_STOICHIOMETRY must be a positive multiple of NCOMP (" + std::to_string(nComp) + ")");

			nReactions = numElements / nComp;
		}

		if (solid)
		{
			const unsigned int nBoundTotal = static_cast<unsigned int>(_nTotalBoundStates);
			if (nBoundTotal == 0)
				throw InvalidParameterException("THERMO_STOICHIOMETRY_SOLID acts on bound states, but there are none here. "
					"It belongs in a particle type with bound states, as a solid_reaction or a cross_phase_reaction");

			const std::size_t numElements = paramProvider.numElements("THERMO_STOICHIOMETRY_SOLID");
			if ((numElements == 0) || (numElements % nBoundTotal != 0))
				throw InvalidParameterException("Size of field THERMO_STOICHIOMETRY_SOLID must be a positive multiple of the number of bound states ("
					+ std::to_string(nBoundTotal) + ")");

			const unsigned int nSolidReactions = numElements / nBoundTotal;
			if (liquid && (nSolidReactions != nReactions))
				throw InvalidParameterException("THERMO_STOICHIOMETRY and THERMO_STOICHIOMETRY_SOLID have to describe the same number of reactions, but describe "
					+ std::to_string(nReactions) + " and " + std::to_string(nSolidReactions));

			nReactions = nSolidReactions;
		}

		_nLiquidRows = liquid ? nComp : 0;
		_nSolidRows = solid ? static_cast<unsigned int>(_nTotalBoundStates) : 0;

		_stoichiometry.resize(_nLiquidRows + _nSolidRows, nReactions);
		_expFwd.resize(_nLiquidRows + _nSolidRows, nReactions);
		_expBwd.resize(_nLiquidRows + _nSolidRows, nReactions);

		return true;
	}

	virtual bool configure(IParameterProvider& paramProvider, UnitOpIdx unitOpIdx, ParticleTypeIdx parTypeIdx)
	{
		if (!DynamicReactionModelBase::configure(paramProvider, unitOpIdx, parTypeIdx))
			return false;

		// The hosting models solve rapid equilibrium in the liquid only. Rejecting it here also
		// catches a reaction on bound states placed among the liquid reactions by mistake.
		if ((_nSolidRows > 0) && hasQuasiStationaryReactions())
			throw InvalidParameterException("Rapid equilibrium (IS_KINETIC = 0) is available in the liquid only, so a reaction with "
				"THERMO_STOICHIOMETRY_SOLID has to be kinetic. A large THERMO_KFWD relaxes onto the same equilibrium");

		return true;
	}

	virtual unsigned int numReactions() const CADET_NOEXCEPT { return _stoichiometry.columns(); }
	virtual unsigned int numReactionsLiquid() const CADET_NOEXCEPT { return 0; }
	virtual unsigned int numReactionsCombined() const CADET_NOEXCEPT { return 0; }

	virtual bool supportsConservedMoieties() const CADET_NOEXCEPT { return true; }

	virtual double getStoichiometry(unsigned int component, unsigned int reaction) const CADET_NOEXCEPT
	{
		// The conserved moieties are those of the liquid, which a reaction on bound states has no part in
		if (component >= _nLiquidRows)
			return 0.0;

		return static_cast<double>(_stoichiometry.native(component, reaction));
	}

	CADET_DYNAMICREACTIONMODEL_BOILERPLATE

protected:
	ParamHandler_t _paramHandler; //!< Handles parameters and their dependence on external functions

	linalg::ActiveDenseMatrix _stoichiometry; //!< One row per state the reaction acts on, liquid ones first
	linalg::ActiveDenseMatrix _expFwd;
	linalg::ActiveDenseMatrix _expBwd;

	unsigned int _nLiquidRows; //!< Number of rows that are components of the liquid, NCOMP or 0
	unsigned int _nSolidRows;  //!< Number of rows that are bound states, all of the particle type's or 0
	double _phaseRatio;        //!< Liquid volume per solid volume, for a reaction across the phases

	std::vector<double> _charge; //!< Charge number of each state, zero for the bound ones
	std::vector<double> _cRef;   //!< Reference concentration of each state [mol/m^3 of its phase]

	ActivityModel _activityModel;
	std::vector<double> _dhA;     //!< Debye-Hueckel A parameter, for all sections or for each
	std::vector<double> _dhKappa; //!< Product of the Debye-Hueckel B parameter and the ion diameter, for all sections or for each
	std::vector<double> _sitEpsilon; //!< SIT interaction coefficients, NCOMP x NCOMP row-major [kg/mol]
	double _ionicStrengthBg; //!< Background ionic strength [mol/m^3]
	unsigned int _nSections; //!< Number of sections the fields given per section hold values for, 1 without any

	/**
	 * @brief The values of the section an evaluation is called in
	 */
	struct SectionValues
	{
		unsigned int kFwdOffset; //!< Index of the section's first forward rate constant
		unsigned int kEqOffset;  //!< Index of the section's first equilibrium constant
		double dhA;              //!< Debye-Hueckel A parameter
		double dhKappa;          //!< Product of the Debye-Hueckel B parameter and the ion diameter
	};

	inline int maxNumReactions() const CADET_NOEXCEPT { return _stoichiometry.columns(); }

	/**
	 * @brief Selects the values of a section
	 * @details The solver does not tell a reaction how many sections the simulation has, so a
	 *          configuration with values for too few is refused once it reaches one it lacks.
	 * @param [in] secIdx Index of the section
	 * @throws InvalidParameterException if the fields given per section have no values for it
	 */
	SectionValues sectionValues(unsigned int secIdx) const
	{
		if (_nSections == 1)
			return SectionValues{0, 0, _dhA[0], _dhKappa[0]};

		if (secIdx >= _nSections)
			throw InvalidParameterException(std::string(identifier()) + " has values for " + std::to_string(_nSections)
				+ " sections, but the simulation reaches section " + std::to_string(secIdx) + ", counting from 0");

		const unsigned int nReac = _stoichiometry.columns();
		return SectionValues{
			(_paramHandler.kFwd().size() > nReac) ? secIdx * nReac : 0,
			(_paramHandler.kEq().size() > nReac) ? secIdx * nReac : 0,
			_dhA[(_dhA.size() > 1) ? secIdx : 0],
			_dhKappa[(_dhKappa.size() > 1) ? secIdx : 0]
		};
	}

	virtual bool configureImpl(IParameterProvider& paramProvider, UnitOpIdx unitOpIdx, ParticleTypeIdx parTypeIdx)
	{
		_paramHandler.configure(paramProvider, maxNumReactions(), _nComp, _nBoundStates);
		_paramHandler.registerParameters(_parameters, unitOpIdx, parTypeIdx, _nComp, _nBoundStates);
		if constexpr (std::is_same_v<ParamHandler_t, ThermodynamicReactionParamHandler>)
		{
			registerReactionSectionParam(_parameters, unitOpIdx, parTypeIdx, "THERMO_KFWD", _paramHandler.kFwd().get(), maxNumReactions());
			registerReactionSectionParam(_parameters, unitOpIdx, parTypeIdx, "THERMO_KEQ", _paramHandler.kEq().get(), maxNumReactions());
		}

		// Elementary kinetics are the default: a reactant enters the forward rate with its
		// own stoichiometric coefficient, a product enters the backward rate with its own.
		const unsigned int nReac = _stoichiometry.columns();
		if (_nLiquidRows > 0)
		{
			readRows(paramProvider, "THERMO_STOICHIOMETRY", _stoichiometry, 0, _nLiquidRows);
			readExponentRowsOrDefault(paramProvider, "THERMO_EXPONENTS_FWD", "THERMO_STOICHIOMETRY", _expFwd, 0, _nLiquidRows, true);
			readExponentRowsOrDefault(paramProvider, "THERMO_EXPONENTS_BWD", "THERMO_STOICHIOMETRY", _expBwd, 0, _nLiquidRows, false);

			registerCompRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_STOICHIOMETRY", _stoichiometry.data(), _nLiquidRows, nReac);
			registerCompRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_FWD", _expFwd.data(), _nLiquidRows, nReac);
			registerCompRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_BWD", _expBwd.data(), _nLiquidRows, nReac);
		}

		if (_nSolidRows > 0)
		{
			readRows(paramProvider, "THERMO_STOICHIOMETRY_SOLID", _stoichiometry, _nLiquidRows, _nSolidRows);
			readExponentRowsOrDefault(paramProvider, "THERMO_EXPONENTS_FWD_SOLID", "THERMO_STOICHIOMETRY_SOLID", _expFwd, _nLiquidRows, _nSolidRows, true);
			readExponentRowsOrDefault(paramProvider, "THERMO_EXPONENTS_BWD_SOLID", "THERMO_STOICHIOMETRY_SOLID", _expBwd, _nLiquidRows, _nSolidRows, false);

			const unsigned int first = _nLiquidRows * nReac;
			registerBoundStateRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_STOICHIOMETRY_SOLID", _stoichiometry.data() + first, nReac, _nComp, _nBoundStates);
			registerBoundStateRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_FWD_SOLID", _expFwd.data() + first, nReac, _nComp, _nBoundStates);
			registerBoundStateRows(_parameters, unitOpIdx, parTypeIdx, "THERMO_EXPONENTS_BWD_SOLID", _expBwd.data() + first, nReac, _nComp, _nBoundStates);
		}

		// Bound states carry no charge here: their activities are ideal, and the ionic strength
		// is that of the liquid
		const unsigned int nStates = _nLiquidRows + _nSolidRows;
		_charge.assign(nStates, 0.0);
		_cRef.assign(nStates, DefaultCRef);
		if (_nLiquidRows > 0)
		{
			const std::vector<double> charge = readArrayOrDefault(paramProvider, "THERMO_CHARGE", _nLiquidRows, 0.0, "component");
			const std::vector<double> cRef = readArrayOrDefault(paramProvider, "THERMO_CREF", _nLiquidRows, DefaultCRef, "component");
			std::copy(charge.begin(), charge.end(), _charge.begin());
			std::copy(cRef.begin(), cRef.end(), _cRef.begin());
		}
		if (_nSolidRows > 0)
		{
			const std::vector<double> cRef = readArrayOrDefault(paramProvider, "THERMO_CREF_SOLID", _nSolidRows, DefaultCRef, "bound state");
			std::copy(cRef.begin(), cRef.end(), _cRef.begin() + _nLiquidRows);
		}

		for (unsigned int c = 0; c < nStates; ++c)
		{
			if (_cRef[c] > 0.0)
				continue;

			const bool bound = (c >= _nLiquidRows);
			throw InvalidParameterException(std::string(bound ? "THERMO_CREF_SOLID" : "THERMO_CREF") + " has to be positive, but element "
				+ std::to_string(bound ? c - _nLiquidRows : c) + " is " + std::to_string(_cRef[c]));
		}

		// Across the phases one rate enters two balances, each on the volume of its own phase
		_phaseRatio = 1.0;
		if ((_nLiquidRows > 0) && (_nSolidRows > 0))
		{
			if (!paramProvider.exists("THERMO_PHASE_RATIO"))
				throw InvalidParameterException("Field THERMO_PHASE_RATIO, the liquid volume per solid volume, is required by a reaction across the phases");

			_phaseRatio = paramProvider.getDouble("THERMO_PHASE_RATIO");
			if (_phaseRatio <= 0.0)
				throw InvalidParameterException("THERMO_PHASE_RATIO has to be positive, but is " + std::to_string(_phaseRatio));
		}
		else if (paramProvider.exists("THERMO_PHASE_RATIO"))
			throw InvalidParameterException("THERMO_PHASE_RATIO applies to a reaction across the phases, which has both THERMO_STOICHIOMETRY "
				"and THERMO_STOICHIOMETRY_SOLID");

		_activityModel = paramProvider.exists("THERMO_ACTIVITY_MODEL")
			? parseActivityModel(paramProvider.getString("THERMO_ACTIVITY_MODEL"))
			: ActivityModel::Ideal;

		if ((_nLiquidRows == 0) && (_activityModel != ActivityModel::Ideal))
			throw InvalidParameterException("THERMO_ACTIVITY_MODEL describes ions in the liquid, but this reaction acts on bound states only, "
				"whose activities are ideal");

		_ionicStrengthBg = paramProvider.exists("THERMO_IONIC_STRENGTH_BG")
			? paramProvider.getDouble("THERMO_IONIC_STRENGTH_BG") : 0.0;
		if (_ionicStrengthBg < 0.0)
			throw InvalidParameterException("THERMO_IONIC_STRENGTH_BG has to be non-negative, but is " + std::to_string(_ionicStrengthBg));

		// The temperature is reported only: K, k^f and the Debye-Hueckel coefficients come evaluated at it
		const std::vector<double> temperature = readSectionValues(paramProvider, "THERMO_TEMPERATURE", 298.15);
		for (std::size_t i = 0; i < temperature.size(); ++i)
		{
			if (temperature[i] <= 0.0)
				throw InvalidParameterException("THERMO_TEMPERATURE has to be positive, but "
					+ ((temperature.size() > 1) ? "element " + std::to_string(i) + " is " : std::string("is ")) + std::to_string(temperature[i]));
		}

		_dhA = readSectionValues(paramProvider, "THERMO_DH_A", DefaultDebyeHueckelA);
		const std::vector<double> dhB = readSectionValues(paramProvider, "THERMO_DH_B", DefaultDebyeHueckelB);
		const double ionDiameter = paramProvider.exists("THERMO_DH_A_ION") ? paramProvider.getDouble("THERMO_DH_A_ION") : DefaultIonDiameter;
		_dhKappa.resize(dhB.size());
		std::transform(dhB.begin(), dhB.end(), _dhKappa.begin(), [=](double b) { return b * ionDiameter; });

		_sitEpsilon.assign(_nComp * _nComp, 0.0);
		if (_activityModel == ActivityModel::SIT)
		{
			// The NEA keeps B a at 1.5 at every temperature and lets epsilon absorb the rest
			_dhKappa.assign(1, paramProvider.exists("THERMO_SIT_BA") ? paramProvider.getDouble("THERMO_SIT_BA") : DefaultSitBa);
			_sitEpsilon = readInteractionMatrix(paramProvider, "THERMO_SIT_EPSILON");
		}

		// The fields given per section have to agree on the number of sections
		_nSections = 1;
		std::string sectionsGivenBy;
		const auto countSections = [&](const std::string& name, std::size_t nSections)
		{
			if (nSections <= 1)
				return;

			if (_nSections == 1)
			{
				_nSections = static_cast<unsigned int>(nSections);
				sectionsGivenBy = name;
			}
			else if (nSections != _nSections)
				throw InvalidParameterException(name + " has values for " + std::to_string(nSections) + " sections, but " + sectionsGivenBy
					+ " for " + std::to_string(_nSections) + ". A field holds for every section, or gives values for each");
		};
		countSections("THERMO_KFWD", _paramHandler.kFwd().size() / nReac);
		countSections("THERMO_KEQ", _paramHandler.kEq().size() / nReac);
		countSections("THERMO_TEMPERATURE", temperature.size());
		countSections("THERMO_DH_A", _dhA.size());
		countSections("THERMO_DH_B", dhB.size());

		if (_activityModel != ActivityModel::Ideal)
		{
			const bool chargedSpeciesPresent = std::any_of(_charge.begin(), _charge.end(),
				[](double z) { return z != 0.0; });
			const bool interactionsPresent = std::any_of(_sitEpsilon.begin(), _sitEpsilon.end(),
				[](double e) { return e != 0.0; });
			if (!chargedSpeciesPresent && !interactionsPresent)
				LOG(Warning) << identifier() << ": an activity model is selected but THERMO_CHARGE is zero for every "
					"component, so the activity coefficients stay at unity. Set the charge numbers to enable the correction.";

			// The default A and B hold for water at 25 degC. Away from that the coefficients
			// themselves shift, which this model does not track.
			const auto away = std::find_if(temperature.begin(), temperature.end(), [](double T) { return std::abs(T - 298.15) > 5.0; });
			if (!paramProvider.exists("THERMO_DH_A") && (away != temperature.end()))
				LOG(Warning) << identifier() << ": THERMO_TEMPERATURE is " << *away << " K"
					<< ((temperature.size() > 1) ? " in section " + std::to_string(away - temperature.begin()) : std::string())
					<< " but the default Debye-Hueckel coefficient is the 25 degC value for water. Supply THERMO_DH_A for this temperature.";
		}

		return true;
	}

	/**
	 * @brief Reads rows of a matrix from a field that holds exactly those rows
	 * @param [in] firstRow First row of @p mat to fill
	 * @param [in] nRows Number of rows the field holds
	 */
	void readRows(IParameterProvider& paramProvider, const std::string& name, linalg::ActiveDenseMatrix& mat,
		unsigned int firstRow, unsigned int nRows) const
	{
		const std::vector<double> values = paramProvider.getDoubleArray(name);
		const std::size_t count = static_cast<std::size_t>(nRows) * mat.columns();
		if (values.size() != count)
			throw InvalidParameterException(name + " has changed size (expected " + std::to_string(count) + " elements)");

		std::copy(values.begin(), values.end(), mat.data() + static_cast<std::size_t>(firstRow) * mat.columns());
	}

	/**
	 * @brief Reads rows of a reaction order matrix, defaulting to elementary kinetics
	 * @param [in] stoichiometryName Field that holds the stoichiometric coefficients of the same rows
	 * @param [in] firstRow First row of @p mat to fill
	 * @param [in] nRows Number of rows the field holds
	 * @param [in] reactants @c true to default to the reactant side, @c false for the product side
	 */
	void readExponentRowsOrDefault(IParameterProvider& paramProvider, const std::string& name, const std::string& stoichiometryName,
		linalg::ActiveDenseMatrix& mat, unsigned int firstRow, unsigned int nRows, bool reactants) const
	{
		const std::size_t first = static_cast<std::size_t>(firstRow) * mat.columns();
		const std::size_t count = static_cast<std::size_t>(nRows) * mat.columns();

		if (paramProvider.exists(name))
		{
			const std::vector<double> values = paramProvider.getDoubleArray(name);
			if (values.size() != count)
				throw InvalidParameterException("Expected " + name + " and " + stoichiometryName + " to be of the same size (" + std::to_string(count) + ")");

			if (std::any_of(values.begin(), values.end(), [](double v) { return v < 0.0; }))
				throw InvalidParameterException(name + " has to be non-negative");

			std::copy(values.begin(), values.end(), mat.data() + first);
			return;
		}

		const double sign = reactants ? -1.0 : 1.0;
		std::transform(_stoichiometry.data() + first, _stoichiometry.data() + first + count, mat.data() + first,
			[sign](const active& v) { return std::max(0.0, sign * static_cast<double>(v)); });
	}

	/**
	 * @brief Reads a symmetric NCOMP x NCOMP matrix of pair interaction coefficients
	 * @details Required with SIT, since without it the model would reduce to Debye-Hueckel
	 *          without saying so. A pair holds in both orders, so the matrix has to be symmetric.
	 */
	std::vector<double> readInteractionMatrix(IParameterProvider& paramProvider, const std::string& name) const
	{
		if (!paramProvider.exists(name))
			throw InvalidParameterException("Field " + name + " is required by THERMO_ACTIVITY_MODEL SIT");

		const std::vector<double> values = paramProvider.getDoubleArray(name);
		if (values.size() != static_cast<std::size_t>(_nComp * _nComp))
			throw InvalidParameterException("Expected " + name + " to have NCOMP^2 (" + std::to_string(_nComp * _nComp) + ") elements");

		for (int i = 0; i < _nComp; ++i)
		{
			for (int k = i + 1; k < _nComp; ++k)
			{
				if (values[i * _nComp + k] != values[k * _nComp + i])
					throw InvalidParameterException(name + " has to be symmetric, but elements (" + std::to_string(i) + ", "
						+ std::to_string(k) + ") and (" + std::to_string(k) + ", " + std::to_string(i) + ") differ");
			}
		}

		return values;
	}

	/**
	 * @brief Reads an array with one element per state, or fills it with a default
	 * @param [in] perWhat What each element belongs to, for the error message
	 */
	std::vector<double> readArrayOrDefault(IParameterProvider& paramProvider, const std::string& name, unsigned int size,
		double defaultValue, const std::string& perWhat) const
	{
		if (!paramProvider.exists(name))
			return std::vector<double>(size, defaultValue);

		std::vector<double> values = paramProvider.getDoubleArray(name);
		if (values.size() != size)
			throw InvalidParameterException("Expected " + name + " to have " + std::to_string(size) + " elements, one per " + perWhat);

		return values;
	}

	/**
	 * @brief Computes activity coefficients and activities for one cell
	 * @details Writes @f$ \gamma_i @f$ and @f$ a_i = \gamma_i c_i / c^\circ_i @f$. The ionic
	 *          strength is formed once from the whole local composition, so every reaction in
	 *          the cell sees the same @f$ I @f$. Bound states have no charge and stay ideal.
	 * @param [in] nStates Number of states, all rows of the reaction
	 * @param [in] sec Values of the current section
	 */
	template <typename ValueType, typename StateType>
	void computeActivities(unsigned int nStates, StateType const* y, const SectionValues& sec, ValueType* gamma, ValueType* activity) const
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

		// Debye-Hueckel, Davies and SIT are all formulated on a molar ionic strength
		const ValueType shape = activityShape<ValueType>(_activityModel, ionicStrength / 1000.0, sec.dhKappa);

		for (unsigned int c = 0; c < nStates; ++c)
		{
			if ((_activityModel == ActivityModel::SIT) && (c < _nLiquidRows))
				gamma[c] = adExp(-LN10 * sec.dhA * _charge[c] * _charge[c] * shape + LN10 * interactionSum<ValueType>(c, y));
			else if (_charge[c] == 0.0)
				gamma[c] = 1.0;
			else
				gamma[c] = adExp(-LN10 * sec.dhA * _charge[c] * _charge[c] * shape);

			activity[c] = gamma[c] * static_cast<ValueType>(y[c]) / _cRef[c];
		}
	}

	/**
	 * @brief The SIT interaction sum @f$ \sum_k \varepsilon_{ck} m_k @f$ of one component
	 * @details The concentration [mol/m^3] stands in for the molality [mol/kg] as
	 *          @f$ m_k = c_k / 1000 @f$, as the ionic strength does. The sum runs over the
	 *          components of the liquid, which come first among the states.
	 */
	template <typename ValueType, typename StateType>
	ValueType interactionSum(unsigned int c, StateType const* y) const
	{
		ValueType sum = 0.0;
		for (unsigned int k = 0; k < _nLiquidRows; ++k)
		{
			const double epsilon = _sitEpsilon[c * _nComp + k];
			if (epsilon != 0.0)
				sum += epsilon / 1000.0 * static_cast<ValueType>(y[k]);
		}
		return sum;
	}

	/**
	 * @brief Computes the net flux of one reaction from its activities
	 */
	template <typename FluxType, typename ActivityType, typename ParamsHandle>
	FluxType reactionFlux(unsigned int r, unsigned int nStates, ActivityType const* activity, const ParamsHandle& p,
		const SectionValues& sec) const
	{
		const FluxType kFwd = static_cast<FluxType>(p->kFwd[sec.kFwdOffset + r]);
		const FluxType kBwd = kFwd / static_cast<FluxType>(p->kEq[sec.kEqOffset + r]);

		const FluxType fwd = powerProduct<FluxType>(r, nStates, _expFwd, activity);
		const FluxType bwd = powerProduct<FluxType>(r, nStates, _expBwd, activity);

		return kFwd * fwd - kBwd * bwd;
	}

	/**
	 * @brief Whether the reaction acts on the liquid and on the bound states at once
	 */
	inline bool actsAcrossPhases() const CADET_NOEXCEPT { return (_nLiquidRows > 0) && (_nSolidRows > 0); }

	/**
	 * @brief The stoichiometry fields given, as a configuration names them
	 */
	const char* stoichiometryFields() const CADET_NOEXCEPT
	{
		if (actsAcrossPhases())
			return "THERMO_STOICHIOMETRY and THERMO_STOICHIOMETRY_SOLID";
		return (_nSolidRows > 0) ? "THERMO_STOICHIOMETRY_SOLID only" : "THERMO_STOICHIOMETRY only";
	}

	/**
	 * @brief The group of the hosting model that the stoichiometry fields call for
	 */
	const char* fittingGroup() const CADET_NOEXCEPT
	{
		if (actsAcrossPhases())
			return "cross_phase_reaction";
		return (_nSolidRows > 0) ? "solid_reaction" : "liquid_reaction";
	}

	/**
	 * @brief Refuses to run in a group of the hosting model that does not fit the stoichiometries
	 * @details The solver does not tell a reaction which group it sits in, and ignores what its
	 *          residual returns, but each group calls it in its own way. A liquid_reaction group hands
	 *          the flux methods the NCOMP components and a solid_reaction group the bound states,
	 *          while a cross_phase_reaction group calls the combined methods with both. A reaction in
	 *          a group that does not fit is refused at its first evaluation, which the simulator makes
	 *          before it integrates, instead of being left out of the simulation or run on states it
	 *          was not written for. The one misplacement this cannot see is a reaction of one phase in
	 *          the group of the other when there are as many bound states as components.
	 * @param [in] combined Whether the call came through the combined methods
	 * @param [in] nStates Number of states handed to the flux methods, unused for the combined ones
	 * @throws InvalidParameterException if the group does not fit
	 */
	void requireFittingGroup(bool combined, unsigned int nStates) const
	{
		if (combined ? actsAcrossPhases() : (!actsAcrossPhases() && (nStates == _nLiquidRows + _nSolidRows)))
			return;

		std::string group = "cross_phase_reaction";
		if (!combined)
		{
			const bool components = (nStates == static_cast<unsigned int>(_nComp));
			const bool boundStates = (nStates == static_cast<unsigned int>(_nTotalBoundStates));
			if (components == boundStates)
				group = "liquid_reaction or solid_reaction";
			else
				group = components ? "liquid_reaction" : "solid_reaction";
		}

		throw InvalidParameterException(std::string(identifier()) + " with " + stoichiometryFields() + " belongs in a "
			+ fittingGroup() + " group, but sits in a " + group + " group");
	}

	template <typename StateType, typename ResidualType, typename ParamType, typename FactorType>
	int residualFluxImpl(double t, unsigned int secIdx, const ColumnPosition& colPos,
		const unsigned int nStates, StateType const* y, ResidualType* res, const FactorType& factor, LinearBufferAllocator workSpace) const
	{
		requireFittingGroup(false, nStates);

		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		typedef typename DoubleActivePromoter<StateType, ParamType>::type flux_t;

		BufferedArray<flux_t> fluxes = workSpace.array<flux_t>(maxNumReactions());
		BufferedArray<flux_t> gamma = workSpace.array<flux_t>(nStates);
		BufferedArray<flux_t> activity = workSpace.array<flux_t>(nStates);

		computeActivities<flux_t>(nStates, y, sec, static_cast<flux_t*>(gamma), static_cast<flux_t*>(activity));

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (_reactionQuasistationarity[r])
			{
				fluxes[r] = 0.0;
				continue;
			}

			fluxes[r] = reactionFlux<flux_t>(r, nStates, static_cast<flux_t*>(activity), p, sec);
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
	 *          an ideal model does not have. SIT adds
	 *          @f$ k P \frac{\ln 10}{1000} \sum_i e_i \varepsilon_{ik} @f$, the coupling through
	 *          its interaction sum.
	 */
	void fluxGradient(double* grad, unsigned int r, unsigned int nStates, double const* activity,
		double const* gamma, double dShape, double dhA, double kFwd, double kBwd, double* scratch) const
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
		const double dLnGammaFactor = -LN10 * dhA * dShape / 1000.0;
		const double couplingFwd = prodFwd * dLnGammaFactor * chargeWeightFwd;
		const double couplingBwd = prodBwd * dLnGammaFactor * chargeWeightBwd;

		for (unsigned int c = 0; c < nStates; ++c)
		{
			const double dActivity = gamma[c] / _cRef[c];
			const double halfZ2 = 0.5 * _charge[c] * _charge[c];

			double dFwd = gradFwd[c] * dActivity + halfZ2 * couplingFwd;
			double dBwd = gradBwd[c] * dActivity + halfZ2 * couplingBwd;

			if ((_activityModel == ActivityModel::SIT) && (c < _nLiquidRows))
			{
				// dln(gamma_i)/dc_c at fixed I is ln(10) * eps_ic / 1000, between components of the liquid
				double interactionFwd = 0.0;
				double interactionBwd = 0.0;
				for (unsigned int i = 0; i < _nLiquidRows; ++i)
				{
					const double epsilon = _sitEpsilon[i * _nComp + c];
					interactionFwd += static_cast<double>(_expFwd.native(i, r)) * epsilon;
					interactionBwd += static_cast<double>(_expBwd.native(i, r)) * epsilon;
				}
				dFwd += prodFwd * LN10 / 1000.0 * interactionFwd;
				dBwd += prodBwd * LN10 / 1000.0 * interactionBwd;
			}

			grad[c] = kFwd * dFwd - kBwd * dBwd;
		}
	}

	/**
	 * @brief Prepares the double precision activity state the Jacobian routines share
	 */
	void prepareJacobianState(unsigned int nStates, double const* y, const SectionValues& sec, double* gamma,
		double* activity, double& dShape) const
	{
		computeActivities<double>(nStates, y, sec, gamma, activity);

		dShape = 0.0;
		if (_activityModel == ActivityModel::Ideal)
			return;

		double ionicStrength = _ionicStrengthBg;
		for (unsigned int c = 0; c < nStates; ++c)
			ionicStrength += 0.5 * _charge[c] * _charge[c] * y[c];

		dShape = activityShapeDerivative(_activityModel, ionicStrength / 1000.0, sec.dhKappa);
	}

	template <typename RowIterator>
	void jacobianFluxImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, const unsigned int nStates,
		double const* y, double factor, const RowIterator& jac, LinearBufferAllocator workSpace) const
	{
		requireFittingGroup(false, nStates);

		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<double> buffer = workSpace.array<double>(5 * nStates);
		double* const gamma = static_cast<double*>(buffer);
		double* const activity = gamma + nStates;
		double* const grad = activity + nStates;
		double* const scratch = grad + nStates;

		double dShape = 0.0;
		prepareJacobianState(nStates, y, sec, gamma, activity, dShape);

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (_reactionQuasistationarity[r])
				continue;

			const double kFwd = static_cast<double>(p->kFwd[sec.kFwdOffset + r]);
			const double kBwd = kFwd / static_cast<double>(p->kEq[sec.kEqOffset + r]);

			fluxGradient(grad, r, nStates, activity, gamma, dShape, sec.dhA, kFwd, kBwd, scratch);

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

	/**
	 * @brief Adds @f$ \alpha \sum_j \nu_{ij} \varphi_j @f$ for a block of rows of the stoichiometric matrix
	 * @param [in] firstRow First row of the block
	 * @param [in] nRows Number of rows in the block
	 * @param [in] alpha Factor in front of the reaction terms
	 */
	template <typename FluxType, typename ResidualType>
	void addReactionTerms(unsigned int firstRow, unsigned int nRows, FluxType const* fluxes, double alpha, ResidualType* res) const
	{
		for (unsigned int row = 0; row < nRows; ++row)
		{
			for (int r = 0; r < _stoichiometry.columns(); ++r)
				res[row] += alpha * static_cast<typename DoubleDemoter<ResidualType>::type>(_stoichiometry.native(firstRow + row, r))
					* static_cast<typename DoubleActiveDemoter<ResidualType, FluxType>::type>(fluxes[r]);
		}
	}

	/**
	 * @brief Residual of a reaction across the phases
	 * @details The liquid and the bound states are put together into one state, components
	 *          first, so the rate is formed as in one phase. The liquid rows receive it per volume
	 *          of liquid and the bound states per volume of solid, which is @f$ \beta @f$ times as
	 *          much for the same amount.
	 */
	template <typename StateType, typename ResidualType, typename ParamType>
	int residualCombinedImpl(double t, unsigned int secIdx, const ColumnPosition& colPos,
		StateType const* yLiquid, StateType const* ySolid, ResidualType* resLiquid, ResidualType* resSolid,
		double factor, LinearBufferAllocator workSpace) const
	{
		requireFittingGroup(true, 0);

		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		typedef typename DoubleActivePromoter<StateType, ParamType>::type flux_t;

		const unsigned int nStates = _nLiquidRows + _nSolidRows;
		BufferedArray<flux_t> fluxes = workSpace.array<flux_t>(maxNumReactions());
		BufferedArray<flux_t> state = workSpace.array<flux_t>(nStates);
		BufferedArray<flux_t> gamma = workSpace.array<flux_t>(nStates);
		BufferedArray<flux_t> activity = workSpace.array<flux_t>(nStates);

		flux_t* const y = static_cast<flux_t*>(state);
		std::copy(yLiquid, yLiquid + _nLiquidRows, y);
		std::copy(ySolid, ySolid + _nSolidRows, y + _nLiquidRows);

		computeActivities<flux_t>(nStates, y, sec, static_cast<flux_t*>(gamma), static_cast<flux_t*>(activity));

		// Rapid equilibrium is rejected for reactions on bound states, so every reaction here is kinetic
		for (int r = 0; r < _stoichiometry.columns(); ++r)
			fluxes[r] = reactionFlux<flux_t>(r, nStates, static_cast<flux_t*>(activity), p, sec);

		addReactionTerms(0, _nLiquidRows, static_cast<flux_t*>(fluxes), factor, resLiquid);
		addReactionTerms(_nLiquidRows, _nSolidRows, static_cast<flux_t*>(fluxes), factor * _phaseRatio, resSolid);

		return 0;
	}

	/**
	 * @brief Analytic Jacobian of a reaction across the phases
	 * @details The gradient of a rate runs over the liquid and the bound states alike. Their rows
	 *          lie in two blocks of the cell Jacobian, and the columns of both begin with the
	 *          liquid, followed by the bound states.
	 */
	template <typename RowIteratorLiquid, typename RowIteratorSolid>
	void jacobianCombinedImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, double const* yLiquid,
		double const* ySolid, double factor, const RowIteratorLiquid& jacLiquid, const RowIteratorSolid& jacSolid,
		LinearBufferAllocator workSpace) const
	{
		requireFittingGroup(true, 0);

		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		const unsigned int nStates = _nLiquidRows + _nSolidRows;
		BufferedArray<double> buffer = workSpace.array<double>(6 * nStates);
		double* const y = static_cast<double*>(buffer);
		double* const gamma = y + nStates;
		double* const activity = gamma + nStates;
		double* const grad = activity + nStates;
		double* const scratch = grad + nStates;

		std::copy(yLiquid, yLiquid + _nLiquidRows, y);
		std::copy(ySolid, ySolid + _nSolidRows, y + _nLiquidRows);

		double dShape = 0.0;
		prepareJacobianState(nStates, y, sec, gamma, activity, dShape);

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			const double kFwd = static_cast<double>(p->kFwd[sec.kFwdOffset + r]);
			const double kBwd = kFwd / static_cast<double>(p->kEq[sec.kEqOffset + r]);

			fluxGradient(grad, r, nStates, activity, gamma, dShape, sec.dhA, kFwd, kBwd, scratch);

			RowIteratorLiquid curLiquid = jacLiquid;
			for (unsigned int row = 0; row < _nLiquidRows; ++row, ++curLiquid)
			{
				const double colFactor = static_cast<double>(_stoichiometry.native(row, r)) * factor;
				if (colFactor == 0.0)
					continue;

				for (unsigned int col = 0; col < nStates; ++col)
					curLiquid[static_cast<int>(col) - static_cast<int>(row)] += colFactor * grad[col];
			}

			// A bound state sits _nLiquidRows rows further down in the cell than its index
			RowIteratorSolid curSolid = jacSolid;
			for (unsigned int row = 0; row < _nSolidRows; ++row, ++curSolid)
			{
				const double colFactor = static_cast<double>(_stoichiometry.native(_nLiquidRows + row, r)) * factor * _phaseRatio;
				if (colFactor == 0.0)
					continue;

				for (unsigned int col = 0; col < nStates; ++col)
					curSolid[static_cast<int>(col) - static_cast<int>(_nLiquidRows + row)] += colFactor * grad[col];
			}
		}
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
		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<ResidualType> gamma = workSpace.array<ResidualType>(nStates);
		BufferedArray<ResidualType> activity = workSpace.array<ResidualType>(nStates);

		computeActivities<ResidualType>(nStates, y, sec, static_cast<ResidualType*>(gamma), static_cast<ResidualType*>(activity));

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (!_reactionQuasistationarity[r])
				continue;

			ResidualType const* const a = static_cast<ResidualType*>(activity);
			const ResidualType fwd = powerProduct<ResidualType>(r, nStates, _expFwd, a);
			const ResidualType bwd = powerProduct<ResidualType>(r, nStates, _expBwd, a);

			res[eqIdx] = fwd - bwd / static_cast<ResidualType>(p->kEq[sec.kEqOffset + r]);
			++eqIdx;
		}

		return 0;
	}

	template <typename RowIterator>
	void jacobianEquilibriumImpl(double t, unsigned int secIdx, const ColumnPosition& colPos, const unsigned int nStates,
		double const* y, unsigned int& eqIdx, unsigned int eqRowOffset, const RowIterator& jac,
		LinearBufferAllocator workSpace) const
	{
		const SectionValues sec = sectionValues(secIdx);
		typename ParamHandler_t::ParamsHandle const p = _paramHandler.update(t, secIdx, colPos, _nComp, _nBoundStates, workSpace);

		BufferedArray<double> buffer = workSpace.array<double>(5 * nStates);
		double* const gamma = static_cast<double*>(buffer);
		double* const activity = gamma + nStates;
		double* const grad = activity + nStates;
		double* const scratch = grad + nStates;

		double dShape = 0.0;
		prepareJacobianState(nStates, y, sec, gamma, activity, dShape);

		for (int r = 0; r < _stoichiometry.columns(); ++r)
		{
			if (!_reactionQuasistationarity[r])
				continue;

			// The constraint is the flux scaled by 1/k^f, so the same gradient applies with
			// a unit forward and an inverse equilibrium coefficient.
			fluxGradient(grad, r, nStates, activity, gamma, dShape, sec.dhA,
				1.0, 1.0 / static_cast<double>(p->kEq[sec.kEqOffset + r]), scratch);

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
