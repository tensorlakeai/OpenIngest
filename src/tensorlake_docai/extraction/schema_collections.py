# SPDX-License-Identifier: Apache-2.0
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import date


class PageHeader(BaseModel):
    """Header information found at the top of each page"""

    page_number: int = Field(..., description="Page number")
    property_address: str = Field(..., description="Property address in header")


class PageFooter(BaseModel):
    """Footer information found at the bottom of each page"""

    page_number: int = Field(..., description="Page number")
    buyer_initials: bool = Field(..., description="Buyer initials present")
    seller_initials: bool = Field(..., description="Seller initials present")


class Parties(BaseModel):
    """Party information found in section 1"""

    seller: str = Field(
        ...,
        description="Full seller name(s), section 1, between 'The parties to this contract are' and '(Seller)'",
    )
    buyer: str = Field(
        ..., description="Full buyer name(s), section 1, to the right of '(Seller) and'"
    )


class Property(BaseModel):
    """Property details found in section 2"""

    lot: str = Field(
        ..., description="Lot number(s)/character(s), section 2A, to the right of 'LAND: Lot'"
    )
    block: str = Field(
        ..., description="Block number(s)/character(s), section 2A, to the right of 'Block'"
    )
    addition: str = Field(
        ...,
        description="Addition name, section 2A, after comma separating Block value and before 'Addition'",
    )
    city: str = Field(..., description="Property city, section 2A, to the right of 'City of'")
    county: str = Field(..., description="Property county, section 2A, to the right of 'County of'")
    address: str = Field(..., description="Street address, section 2A, to the right of 'known as'")
    zip_code: str = Field(
        ..., description="ZIP code, section 2A, to the right of the address value"
    )
    exclusions: str = Field(
        ...,
        description="Items excluded from sale, section 2D, after 'EXCLUSIONS:' and 'must be removed prior to delivery of possession:'",
    )


class SalesPrice(BaseModel):
    """Sales price and financing information found in section 3"""

    cash_portion: str = Field(
        ...,
        description="Cash portion amount, section 3A, to the right of 'Cash portion of Sales Price payable by Buyer at closing'",
    )
    third_party_financing_addendum: bool = Field(
        ...,
        description="Third party financing addendum checkbox, section 3B,  'Third Party Financing Addendum'",
    )
    loan_assumption_addendum: bool = Field(
        ...,
        description="Loan assumption addendum checkbox, section 3B,  'Loan Assumption Addendum'",
    )
    seller_financing_addendum: bool = Field(
        ...,
        description="Seller financing addendum checkbox, section 3B,  'Seller Financing Addendum'",
    )
    sum_financing: str = Field(
        ..., description="Total financing amount, section 3B, to the right of financing addenda"
    )
    sum_total: str = Field(
        ...,
        description="Total sales price, section 3C, to the right of 'Sales Price (Sum of A and B)'",
    )


class Leases(BaseModel):
    """Lease information found in section 4"""

    residential_leases: bool = Field(
        ..., description="Residential leases checkbox, section 4A,  'RESIDENTIAL LEASES:'"
    )
    fixture_leases: bool = Field(
        ..., description="Fixture leases checkbox, section 4B,  'FIXTURE LEASES:'"
    )
    natural_resource_leases: bool = Field(
        ..., description="Natural resource leases checkbox, section 4C,  'NATURAL RESOURCE LEASES:'"
    )
    natural_resource_leases_copy_delivered: bool = Field(
        ...,
        description="Copy delivered checkbox, section 4C para 1,  'Seller has Delivered to Buyer a Copy'",
    )
    natural_resource_leases_copy_not_delivered: bool = Field(
        ...,
        description="Copy not delivered checkbox, section 4C para 2,  'Seller has not Delivered to Buyer a Copy'",
    )
    natural_resource_leases_buyer_termination_within_days: int = Field(
        ...,
        description="Buyer termination days, section 4C para 2, blank after 'Buyer may terminate the contract within'",
    )


class EarnestMoneyAndTerminationOption(BaseModel):
    """Earnest money and termination details found in section 5"""

    escrow_agent: str = Field(
        ...,
        description="Escrow agent name, section 5A, between 'must deliver to' and '(Escrow Agent)'",
    )
    escrow_agent_address: str = Field(
        ...,
        description="Escrow agent address, section 5A, begins right of '(Escrow Agent) at' wrapping to next line, ends before '(address)'",
    )
    earnest_money: str = Field(
        ..., description="Earnest money amount, section 5A, to the  'as earnest money'"
    )
    option_fee: str = Field(
        ...,
        description="Option fee amount, section 5A, right of 'as earnest money and' preceding 'as the Option Fee'",
    )
    additional_earnest_money: str = Field(
        ...,
        description="Additional earnest money, section 5A para 1, right of 'additional earnest money of $'",
    )
    additional_earnest_money_within_days: int = Field(
        ...,
        description="Days to deliver additional earnest money, section 5A para 1, blank after 'within' preceding 'days after the Effective Date'",
    )
    termination_option_within_days: int = Field(
        ...,
        description="Termination option days, section 5B, blank after 'notice of terminate to Seller within' preceding 'days after the Effective Date'",
    )


class TitlePolicy(BaseModel):
    """Title policy information found in section 6A"""

    seller_expense: bool = Field(
        ..., description="Seller pays title policy checkbox, section 6A,  'Seller's'"
    )
    buyer_expense: bool = Field(
        ..., description="Buyer pays title policy checkbox, section 6A,  'Buyer's expense'"
    )
    title_company: str = Field(
        ..., description="Title company name, section 6A, to the right of 'issued by'"
    )
    standard_exception_to_shortages_in_area_not_amended: bool = Field(
        ...,
        description="Standard exception not amended checkbox, section 6A para 8 item (i) will not be amended or deleted'",
    )
    standard_exception_to_shortages_in_area_amended: bool = Field(
        ...,
        description="Standard exception amended checkbox, section 6A para 8 item ii,  '(ii) will be amended to read'",
    )
    standard_exception_to_shortages_in_area_amended_buyer_expense: bool = Field(
        ..., description="Buyer pays amendment checkbox, section 6A para 8 item ii,  'Buyer'"
    )
    standard_exception_to_shortages_in_area_amended_seller_expense: bool = Field(
        ..., description="Seller pays amendment checkbox, section 6A para 8 item ii,  'Seller'"
    )


class Survey(BaseModel):
    """Survey requirements found in section 6C"""

    seller_existing_survey: bool = Field(
        ..., description="Seller existing survey checkbox, section 6C para 1"
    )
    seller_existing_survey_within_days: int = Field(
        ...,
        description="Days to provide existing survey, section 6C para 1, blank after 'Within' before 'days after the Effective Date'",
    )
    seller_existing_survey_seller_expense: bool = Field(
        ...,
        description="Seller pays for new survey if existing rejected checkbox, section 6C para 1,  'Seller's'",
    )
    seller_existing_survey_buyer_expense: bool = Field(
        ...,
        description="Buyer pays for new survey if existing rejected checkbox, section 6C para 1,  'Buyer's'",
    )
    buyer_new_survey: bool = Field(
        ..., description="Buyer obtaining new survey checkbox, section 6C para 2"
    )
    buyer_new_survey_within_days: int = Field(
        ...,
        description="Days for buyer to obtain survey, section 6C para 2, blank after 'Within' before 'days after the Effective Date'",
    )
    seller_new_survey: bool = Field(
        ..., description="Seller furnishing new survey checkbox, section 6C para 3"
    )
    seller_new_survey_within_days: int = Field(
        ...,
        description="Days for seller to furnish survey, section 6C para 3, blank after 'Within' before 'days after the Effective Date'",
    )


class TitleObjections(BaseModel):
    """Title objections found in section 6D"""

    use_or_activity: str = Field(
        ...,
        description="Prohibited use or activity, section 6D, right of 'prohibit the following use or activity:'",
    )
    within_days: int = Field(
        ...,
        description="Days to object, section 6D, blank after 'the earlier of (i) the Closing Date or (ii)'",
    )


class TitleNotices(BaseModel):
    """Title notices found in section 6E"""

    mandatory_property_owners_association: bool = Field(
        ...,
        description="Mandatory POA membership checkbox, section 6E para 2, after 'The Property'",
    )
    not_mandatory_property_owners_association: bool = Field(
        ...,
        description="No mandatory POA checkbox, section 6E para 2,  'is not subject to mandatory membership'",
    )
    required_notices: str = Field(
        ...,
        description="Required notices list, section 6E para 12, right of 'The following notices have been given or are attached'",
    )


class SellerDisclosureNotice(BaseModel):
    """Seller disclosure notice status found in section 7B"""

    received: bool = Field(
        ...,
        description="Notice received checkbox, section 7B para 1,  'Buyer has received the Notice'",
    )
    not_received: bool = Field(
        ...,
        description="Notice not received checkbox, section 7B para 2,  'Buyer has not received the Notice'",
    )
    not_received_within_days: int = Field(
        ..., description="Days to deliver notice, section 7B para 2, blank after 'Within'"
    )
    not_required: bool = Field(
        ...,
        description="Notice not required checkbox, section 7B para 3,  'Seller is not required to furnish the notice'",
    )


class PropertyConditionAcceptance(BaseModel):
    """Property condition acceptance found in section 7D"""

    as_is: bool = Field(
        ...,
        description="Accept property as is checkbox, section 7D para 1,  'Buyer accepts the Property As Is'",
    )
    as_is_provided: bool = Field(
        ...,
        description="Accept as is with conditions checkbox, section 7D para 2,  'Buyer accepts the Property As Is provided Seller'",
    )
    as_is_provided_repairs_and_treatments: str = Field(
        ...,
        description="Required repairs and treatments, section 7D para 2, text area following 'shall complete the following specific repairs and treatments:'",
    )


class ResidentialServiceContracts(BaseModel):
    """Service contract information found in section 7H"""

    max_reimbursement: str = Field(
        ..., description="Maximum reimbursement amount, section 7H, blank after 'not exceeding $'"
    )


class BrokersAndSalesAgents(BaseModel):
    """Broker disclosures found in section 8A"""

    disclosures: str = Field(
        ...,
        description="Disclosure information, section 8A, text area below 'Disclose if applicable:'",
    )


class Closing(BaseModel):
    """Closing information found in section 9A"""

    closing_date_month_day: str = Field(
        ...,
        description="Closing month and day, section 9A, blank after 'The closing of the sale will be on or before'",
    )
    closing_date_year: int = Field(
        ..., description="Closing year, section 9A, blank after month and day"
    )


class Possession(BaseModel):
    """Possession arrangements found in section 10"""

    buyer_possession_upon_closing: bool = Field(
        ..., description="Possession upon closing checkbox, section 10A, before 'upon closing'"
    )
    buyer_possession_temporary_lease: bool = Field(
        ...,
        description="Possession per temporary lease checkbox, section 10B, before 'according to a temporary residential lease'",
    )


class SettlementSellerExpenses(BaseModel):
    """Settlement expenses found in section 12A"""

    brokerage_fees_amount_selected: bool = Field(
        ...,
        description="Brokerage fee amount option checkbox, section 12A para 1 item b, first checkbox on line following 'Buyer has agreed to pay'",
    )
    brokerage_fees_amount: str = Field(
        ...,
        description="Brokerage fee amount, section 12A para 1 item b, blank after corresponding checkbox",
    )
    brokerage_fees_percentage_selected: bool = Field(
        ...,
        description="Brokerage fee percentage option checkbox, section 12A para 1 item b, checkbox preceding blank with percentage sign",
    )
    brokerage_fees_percentage: str = Field(
        ...,
        description="Brokerage fee percentage, section 12A para 1 item b, blank after checkbox before 'of the Sales Price'",
    )
    max_other_buyer_expenses: str = Field(
        ...,
        description="Max other buyer expenses, section 12A para 1 item c, blank right of 'an amount not to exceed'",
    )


class NoticesToBuyer(BaseModel):
    """Buyer notice contact information found in section 21"""

    address: str = Field(..., description="Buyer contact address, section 21, 'To Buyer at:' field")
    phone_area_code: str = Field(
        ..., description="Buyer phone area code, section 21, 'Phone:' field"
    )
    phone_number: str = Field(..., description="Buyer phone number, section 21, 'Phone:' field")
    email: str = Field(..., description="Buyer email address, section 21, 'E-mail:' field")
    fax: str = Field(..., description="Buyer fax number, section 21, 'Fax:' field")
    agent_copy: str = Field(
        ...,
        description="Buyer agent copy address, section 21, 'With a copy to Buyer's agent at:' field",
    )


class NoticesToSeller(BaseModel):
    """Seller notice contact information found in section 21"""

    address: str = Field(
        ..., description="Seller contact address, section 21, 'To Seller at:' field"
    )
    phone_area_code: str = Field(
        ..., description="Seller phone area code, section 21, 'Phone:' field"
    )
    phone_number: str = Field(..., description="Seller phone number, section 21, 'Phone:' field")
    email: str = Field(..., description="Seller email address, section 21, 'E-mail:' field")
    fax: str = Field(..., description="Seller fax number, section 21, 'Fax:' field")
    agent_copy: str = Field(
        ...,
        description="Seller agent copy address, section 21, 'With a copy to Seller's agent at:' field",
    )


class AgreementOfParties(BaseModel):
    """Addenda checkboxes found in section 22"""

    third_party_financing_addendum: bool = Field(
        ..., description="Third Party Financing Addendum checkbox, section 22"
    )
    seller_financing_addendum: bool = Field(
        ..., description="Seller Financing Addendum checkbox, section 22"
    )
    mandatory_property_owners_association_addendum: bool = Field(
        ..., description="Mandatory POA Addendum checkbox, section 22"
    )
    buyer_temporary_lease_addendum: bool = Field(
        ..., description="Buyer Temporary Residential Lease checkbox, section 22"
    )
    loan_assumption_addendum: bool = Field(
        ..., description="Loan Assumption Addendum checkbox, section 22"
    )
    buyer_sale_of_other_property_addendum: bool = Field(
        ..., description="Sale of Other Property by Buyer Addendum checkbox, section 22"
    )
    oil_gas_minerals_addendum: bool = Field(
        ..., description="Oil, Gas and Other Minerals Addendum checkbox, section 22"
    )
    backup_contract_addendum: bool = Field(
        ..., description="Back-Up Contract Addendum checkbox, section 22"
    )
    coastal_area_addendum: bool = Field(
        ..., description="Coastal Area Property Addendum checkbox, section 22"
    )
    hydrostatic_testing_addendum: bool = Field(
        ..., description="Authorizing Hydrostatic Testing Addendum checkbox, section 22"
    )
    terminate_due_to_lender_appraisal_addendum: bool = Field(
        ...,
        description="Right to Terminate Due to Lender's Appraisal Addendum checkbox, section 22",
    )
    endangered_species_wetlands_addendum: bool = Field(
        ...,
        description="Environmental Assessment/Threatened Species and Wetlands Addendum checkbox, section 22",
    )
    seller_temporary_lease_addendum: bool = Field(
        ..., description="Seller Temporary Residential Lease checkbox, section 22"
    )
    short_sale_addendum: bool = Field(..., description="Short Sale Addendum checkbox, section 22")
    intercoastal_waterway_addendum: bool = Field(
        ...,
        description="Property Located Seaward of Gulf Intracoastal Waterway Addendum checkbox, section 22",
    )
    lead_paint_disclosure_addendum: bool = Field(
        ..., description="Lead-Based Paint Disclosure Addendum checkbox, section 22"
    )
    propane_gas_system_service_area_addendum: bool = Field(
        ..., description="Property in Propane Gas System Service Area Addendum checkbox, section 22"
    )
    residential_leases_addendum: bool = Field(
        ..., description="Residential Leases Addendum checkbox, section 22"
    )
    fixture_leases_addendum: bool = Field(
        ..., description="Fixture Leases Addendum checkbox, section 22"
    )
    improvement_district_assessment_addendum: bool = Field(
        ...,
        description="Notice of Obligation to Pay Improvement District Assessment checkbox, section 22",
    )
    section_1031_exchange_addendum: bool = Field(
        ..., description="Section 1031 Exchange Addendum checkbox, section 22"
    )
    other_selected: bool = Field(
        ..., description="Other addenda selected checkbox, section 22, 'Other (list)' checkbox"
    )
    other: str = Field(
        ..., description="Other addenda names, section 22, blank next to 'Other (list)'"
    )


class BuyerAttorney(BaseModel):
    """Buyer attorney information found in section 23"""

    name: str = Field(..., description="Buyer attorney name, section 23, right of 'attorney for'")
    address: str = Field(..., description="Buyer attorney address, section 23, right of 'Address:'")
    phone_area_code: str = Field(
        ..., description="Buyer attorney phone area code, section 23, 'Phone:' field"
    )
    phone_number: str = Field(
        ..., description="Buyer attorney phone number, section 23, 'Phone:' field"
    )
    fax_area_code: str = Field(
        ..., description="Buyer attorney fax area code, section 23, 'Fax:' field"
    )
    fax_number: str = Field(..., description="Buyer attorney fax number, section 23, 'Fax:' field")
    email: str = Field(..., description="Buyer attorney email, section 23, 'E-mail:' field")


class SellerAttorney(BaseModel):
    """Seller attorney information found in section 23"""

    name: str = Field(..., description="Seller attorney name, section 23, right of 'attorney for'")
    address: str = Field(
        ..., description="Seller attorney address, section 23, right of 'Address:'"
    )
    phone_area_code: str = Field(
        ..., description="Seller attorney phone area code, section 23, 'Phone:' field"
    )
    phone_number: str = Field(
        ..., description="Seller attorney phone number, section 23, 'Phone:' field"
    )
    fax_area_code: str = Field(
        ..., description="Seller attorney fax area code, section 23, 'Fax:' field"
    )
    fax_number: str = Field(..., description="Seller attorney fax number, section 23, 'Fax:' field")
    email: str = Field(..., description="Seller attorney email, section 23, 'E-mail:' field")


class ListingBroker(BaseModel):
    """Listing broker information found in Broker Information section"""

    firm_name: str = Field(
        ...,
        description="Listing broker firm name, Broker Info section, field above 'Listing Broker Firm'",
    )
    firm_license_no: str = Field(
        ...,
        description="Listing broker firm license number, Broker Info section, field above 'License No.'",
    )
    represents_seller_and_buyer: bool = Field(
        ...,
        description="Represents both parties checkbox, Broker Info section,  'Seller and Buyer as an intermediary'",
    )
    represents_seller_only: bool = Field(
        ...,
        description="Represents seller only checkbox, Broker Info section,  'Seller only as Seller's agent'",
    )
    phone: str = Field(
        ..., description="Listing broker phone, Broker Info section, field above 'Phone'"
    )
    address: str = Field(
        ...,
        description="Listing broker office address, Broker Info section, field above 'Listing Broker's Office Address'",
    )
    city: str = Field(
        ..., description="Listing broker office city, Broker Info section, field above 'City'"
    )
    state: str = Field(
        ..., description="Listing broker office state, Broker Info section, field above 'State'"
    )
    zip_code: str = Field(
        ..., description="Listing broker office ZIP, Broker Info section, field above 'Zip'"
    )


class ListingAssociate(BaseModel):
    """Listing associate information found in Broker Information section"""

    name: str = Field(
        ...,
        description="Listing associate name, Broker Info section, field above 'Associate's Name'",
    )
    license_no: str = Field(
        ...,
        description="Listing associate license number, Broker Info section, field above 'License No.'",
    )
    team_name: str = Field(
        ..., description="Listing associate team name, Broker Info section, field above 'Team Name'"
    )
    email: str = Field(
        ...,
        description="Listing associate email, Broker Info section, field above 'Associate's Email'",
    )
    phone: str = Field(
        ...,
        description="Listing associate phone, Broker Info section, field above 'Associate's Phone'",
    )
    supervisor_name: str = Field(
        ...,
        description="Listing associate supervisor name, Broker Info section, field above 'Licensed Supervisor of Associate'",
    )
    supervisor_license_no: str = Field(
        ...,
        description="Listing associate supervisor license, Broker Info section, field above 'License No.'",
    )
    address: str = Field(
        ...,
        description="Listing associate office address, Broker Info section, field above 'Other Broker's Address'",
    )
    city: str = Field(
        ..., description="Listing associate office city, Broker Info section, field above 'City'"
    )
    state: str = Field(
        ..., description="Listing associate office state, Broker Info section, field above 'State'"
    )
    zip_code: str = Field(
        ..., description="Listing associate office ZIP, Broker Info section, field above 'Zip'"
    )


class SellingAssociate(BaseModel):
    """Selling associate information found in Broker Information section"""

    name: str = Field(
        ...,
        description="Selling associate name, Broker Info section, field above 'Associate's Name'",
    )
    license_no: str = Field(
        ...,
        description="Selling associate license number, Broker Info section, field above 'License No.'",
    )
    team_name: str = Field(
        ..., description="Selling associate team name, Broker Info section, field above 'Team Name'"
    )
    email: str = Field(
        ...,
        description="Selling associate email, Broker Info section, field above 'Associate's Email'",
    )
    phone: str = Field(
        ...,
        description="Selling associate phone, Broker Info section, field above 'Associate's Phone'",
    )
    supervisor_name: str = Field(
        ...,
        description="Selling associate supervisor name, Broker Info section, field above 'Licensed Supervisor of Associate'",
    )
    supervisor_license_no: str = Field(
        ...,
        description="Selling associate supervisor license, Broker Info section, field above 'License No.'",
    )
    address: str = Field(
        ...,
        description="Selling associate office address, Broker Info section, field above 'Other Broker's Address'",
    )
    city: str = Field(
        ..., description="Selling associate office city, Broker Info section, field above 'City'"
    )
    state: str = Field(
        ..., description="Selling associate office state, Broker Info section, field above 'State'"
    )
    zip_code: str = Field(
        ..., description="Selling associate office ZIP, Broker Info section, field above 'Zip'"
    )


class OtherBroker(BaseModel):
    """Other broker information found in Broker Information section"""

    firm_name: str = Field(
        ...,
        description="Other broker firm name, Broker Info section, field above 'Other Broker Firm'",
    )
    firm_license_no: str = Field(
        ...,
        description="Other broker firm license number, Broker Info section, field above 'License No.'",
    )
    represents_buyer_only: bool = Field(
        ...,
        description="Represents buyer only checkbox, Broker Info section,  'Buyer only as Buyer's agent'",
    )
    represents_seller: bool = Field(
        ...,
        description="Represents seller checkbox, Broker Info section,  'Seller as Listing Broker's subagent'",
    )
    phone: str = Field(
        ..., description="Other broker phone, Broker Info section, field above 'Phone'"
    )
    address: str = Field(
        ...,
        description="Other broker office address, Broker Info section, field above 'Other Broker's Address'",
    )
    city: str = Field(
        ..., description="Other broker office city, Broker Info section, field above 'City'"
    )
    state: str = Field(
        ..., description="Other broker office state, Broker Info section, field above 'State'"
    )
    zip_code: str = Field(
        ..., description="Other broker office ZIP, Broker Info section, field above 'Zip'"
    )


class OtherAssociate(BaseModel):
    """Other associate information found in Broker Information section"""

    name: str = Field(
        ..., description="Other associate name, Broker Info section, field above 'Associate's Name'"
    )
    license_no: str = Field(
        ...,
        description="Other associate license number, Broker Info section, field above 'License No.'",
    )
    team_name: str = Field(
        ..., description="Other associate team name, Broker Info section, field above 'Team Name'"
    )
    email: str = Field(
        ...,
        description="Other associate email, Broker Info section, field above 'Associate's Email'",
    )
    phone: str = Field(
        ...,
        description="Other associate phone, Broker Info section, field above 'Associate's Phone'",
    )
    supervisor_name: str = Field(
        ...,
        description="Other associate supervisor name, Broker Info section, field above 'Licensed Supervisor of Associate'",
    )
    supervisor_license_no: str = Field(
        ...,
        description="Other associate supervisor license, Broker Info section, field above 'License No.'",
    )
    address: str = Field(
        ...,
        description="Other associate office address, Broker Info section, field above 'Other Broker's Address'",
    )
    city: str = Field(
        ..., description="Other associate office city, Broker Info section, field above 'City'"
    )
    state: str = Field(
        ..., description="Other associate office state, Broker Info section, field above 'State'"
    )
    zip_code: str = Field(
        ..., description="Other associate office ZIP, Broker Info section, field above 'Zip'"
    )


class Executed(BaseModel):
    """Contract execution information found at end of contract"""

    day: str = Field(..., description="Execution day, end of contract, 'EXECUTED the' line")
    month: str = Field(..., description="Execution month, end of contract, 'EXECUTED the' line")
    year: str = Field(..., description="Execution year, end of contract, 'EXECUTED the' line")


class BrokerFeeDisclosure(BaseModel):
    """Broker fee disclosure found in Broker Information section"""

    amount_checked: bool = Field(
        ..., description="Broker fee amount option checkbox, bottom of Broker Info section"
    )
    amount: str = Field(
        ..., description="Broker fee amount, bottom of Broker Info section, blank following '$'"
    )
    percentage_checked: bool = Field(
        ..., description="Broker fee percentage option checkbox, bottom of Broker Info section"
    )
    percentage: str = Field(
        ..., description="Broker fee percentage, bottom of Broker Info section, blank following '%'"
    )


class ReceiptBase(BaseModel):
    """Base model for receipt information"""

    amount: str = Field(..., description="Receipt amount, RECEIPT section, right of 'Receipt of $'")
    form: str = Field(..., description="Payment form, RECEIPT section, right of 'in the form of'")
    escrow_agent: str = Field(
        ..., description="Escrow agent name, RECEIPT section, field above 'Escrow Agent'"
    )
    received_by: str = Field(
        ..., description="Received by person, RECEIPT section, field above 'Received by'"
    )
    date: str = Field(..., description="Receipt date, RECEIPT section, field above 'Date'")
    address: str = Field(
        ..., description="Escrow agent address, RECEIPT section, field above 'Address'"
    )
    city: str = Field(..., description="Escrow agent city, RECEIPT section, field above 'City'")
    state: str = Field(..., description="Escrow agent state, RECEIPT section, field above 'State'")
    zip_code: str = Field(
        ..., description="Escrow agent ZIP, RECEIPT section, field above 'Zip Code'"
    )
    email: str = Field(
        ..., description="Escrow agent email, RECEIPT section, field above 'Email Address'"
    )
    phone: str = Field(..., description="Escrow agent phone, RECEIPT section, field above 'Phone'")
    fax: str = Field(..., description="Escrow agent fax, RECEIPT section, field above 'Fax'")


class ReceiptOptionFee(ReceiptBase):
    """Option fee receipt"""

    option_fee: str = Field(..., description="Option fee amount from receipt")


class ReceiptEarnestMoney(ReceiptBase):
    """Earnest money receipt"""

    earnest_money: str = Field(..., description="Earnest money amount from receipt")


class ReceiptContract(ReceiptBase):
    """Contract receipt"""

    contract: str = Field(..., description="Contract amount from receipt")


class ReceiptAdditionalEarnestMoney(ReceiptBase):
    """Additional earnest money receipt"""

    additional_earnest_money: str = Field(
        ..., description="Additional earnest money amount from receipt"
    )


class TexasRealtorContract(BaseModel):
    """Texas Realtor real estate contract data extraction schema - ALL FIELDS REQUIRED"""

    page_headers: List[PageHeader] = Field(
        ..., description="Header information found at the top of each page"
    )
    page_footers: List[PageFooter] = Field(
        ..., description="Footer information found at the bottom of each page"
    )
    parties: Parties = Field(..., description="Party information found in section 1")
    property: Property = Field(..., description="Property details found in section 2")
    sales_price: SalesPrice = Field(
        ..., description="Sales price and financing information found in section 3"
    )
    leases: Leases = Field(..., description="Lease information found in section 4")
    earnest_money_and_termination_option: EarnestMoneyAndTerminationOption = Field(
        ..., description="Earnest money and termination details found in section 5"
    )
    title_policy: TitlePolicy = Field(
        ..., description="Title policy information found in section 6A"
    )
    survey: Survey = Field(..., description="Survey requirements found in section 6C")
    title_objections: TitleObjections = Field(
        ..., description="Title objections found in section 6D"
    )
    title_notices: TitleNotices = Field(..., description="Title notices found in section 6E")
    seller_disclosure_notice: SellerDisclosureNotice = Field(
        ..., description="Seller disclosure notice status found in section 7B"
    )
    property_condition_acceptance: PropertyConditionAcceptance = Field(
        ..., description="Property condition acceptance found in section 7D"
    )
    residential_service_contracts: ResidentialServiceContracts = Field(
        ..., description="Service contract information found in section 7H"
    )
    brokers_and_sales_agents: BrokersAndSalesAgents = Field(
        ..., description="Broker disclosures found in section 8A"
    )
    closing: Closing = Field(..., description="Closing information found in section 9A")
    possession: Possession = Field(..., description="Possession arrangements found in section 10")
    special_provisions: str = Field(..., description="Special provisions or additional terms")
    settlement_seller_expenses: SettlementSellerExpenses = Field(
        ..., description="Settlement expenses found in section 12A"
    )
    notices_to_buyer: NoticesToBuyer = Field(
        ..., description="Buyer notice contact information found in section 21"
    )
    notices_to_seller: NoticesToSeller = Field(
        ..., description="Seller notice contact information found in section 21"
    )
    agreement_of_parties: AgreementOfParties = Field(
        ..., description="Addenda checkboxes found in section 22"
    )
    buyer_attorney: BuyerAttorney = Field(
        ..., description="Buyer attorney information found in section 23"
    )
    seller_attorney: SellerAttorney = Field(
        ..., description="Seller attorney information found in section 23"
    )
    listing_broker: ListingBroker = Field(
        ..., description="Listing broker information found in Broker Information section"
    )
    listing_associate: ListingAssociate = Field(
        ..., description="Listing associate information found in Broker Information section"
    )
    selling_associate: SellingAssociate = Field(
        ..., description="Selling associate information found in Broker Information section"
    )
    other_broker: OtherBroker = Field(
        ..., description="Other broker information found in Broker Information section"
    )
    other_associate: OtherAssociate = Field(
        ..., description="Other associate information found in Broker Information section"
    )
    executed: Executed = Field(
        ..., description="Contract execution information found at end of contract"
    )
    broker_fee_disclosure: BrokerFeeDisclosure = Field(
        ..., description="Broker fee disclosure found in Broker Information section"
    )
    option_fee_receipt: ReceiptOptionFee = Field(..., description="Option fee receipt")
    earnest_money_receipt: ReceiptEarnestMoney = Field(..., description="Earnest money receipt")
    contract_receipt: ReceiptContract = Field(..., description="Contract receipt")
    additional_earnest_money_receipt: ReceiptAdditionalEarnestMoney = Field(
        ..., description="Additional earnest money receipt"
    )
    issues: Optional[list[str]] = Field(
        default=None,
        description="Issues found in the document that may affect the parsing of the document.",
    )


# =======================

acord_json_schema = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "description": "Comprehensive schema for ACORD insurance certificate data extraction",
    "title": "ACORD",
    "type": "object",
    "properties": {
        "document_info": {
            "type": "object",
            "description": "Document metadata",
            "properties": {
                "date": {
                    "type": "string",
                    "description": "Certificate issue date",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                },
                "document_type": {"type": "string", "description": "Type of document"},
                "certificate_number": {
                    "type": "string",
                    "description": "Unique certificate identifier",
                },
                "extraction_time": {"type": "string", "description": "When data was extracted"},
                "description_of_operations_locations_vehicles": {
                    "type": "string",
                    "description": "Description of work/operations covered",
                },
            },
            "required": [
                "date",
                "document_type",
                "certificate_number",
                "extraction_time",
                "description_of_operations_locations_vehicles",
            ],
        },
        "insured": {
            "type": "object",
            "description": "Insured party information",
            "properties": {
                "name": {"type": "string", "description": "Insured company name"},
                "address_state": {"type": "string", "description": "Insured address state"},
                "address_zip_code": {"type": "string", "description": "Insured ZIP code"},
            },
            "required": ["name", "address_state", "address_zip_code"],
        },
        "producer": {
            "type": "object",
            "description": "Insurance producer/agent information",
            "properties": {
                "name": {"type": "string", "description": "Producer company name"},
                "address_state": {"type": "string", "description": "Producer address state"},
                "address_zip_code": {"type": "string", "description": "Producer ZIP code"},
                "contact_person_name": {"type": "string", "description": "Contact person name"},
                "phone": {"type": "string", "description": "Phone number"},
                "fax": {"type": "string", "description": "Fax number"},
                "email": {"type": "string", "format": "email", "description": "Email address"},
            },
            "required": [
                "name",
                "address_state",
                "address_zip_code",
                "contact_person_name",
                "phone",
                "fax",
                "email",
            ],
        },
        "certificate_holder": {
            "type": "object",
            "description": "Certificate holder information",
            "properties": {
                "name": {"type": "string", "description": "Certificate holder name"},
                "address_state": {
                    "type": "string",
                    "description": "Certificate holder address state",
                },
                "address_zip_code": {
                    "type": "string",
                    "description": "Certificate holder ZIP code",
                },
            },
            "required": ["name", "address_state", "address_zip_code"],
        },
        "insurers": {
            "type": "object",
            "description": "Insurance companies information",
            "properties": {
                "insurer_a": {
                    "type": "object",
                    "properties": {
                        "naic": {"type": "string", "description": "NAIC code"},
                        "name": {"type": "string", "description": "Insurer name"},
                    },
                    "required": ["naic", "name"],
                },
                "insurer_b": {
                    "type": "object",
                    "properties": {
                        "naic": {"type": "string", "description": "NAIC code"},
                        "name": {"type": "string", "description": "Insurer name"},
                    },
                    "required": ["naic", "name"],
                },
                "insurer_c": {
                    "type": "object",
                    "properties": {
                        "naic": {"type": "string", "description": "NAIC code"},
                        "name": {"type": "string", "description": "Insurer name"},
                    },
                    "required": ["naic", "name"],
                },
                "insurer_d": {
                    "type": "object",
                    "properties": {
                        "naic": {"type": "string", "description": "NAIC code"},
                        "name": {"type": "string", "description": "Insurer name"},
                    },
                    "required": ["naic", "name"],
                },
            },
            "required": ["insurer_a", "insurer_b", "insurer_c", "insurer_d"],
        },
        "commercial_general_liability": {
            "type": "object",
            "description": "Commercial General Liability coverage",
            "properties": {
                "coverage_indicator": {"type": "boolean", "description": "Whether coverage exists"},
                "policy_number": {"type": "string", "description": "Policy number"},
                "insurer_letter": {
                    "type": "string",
                    "pattern": "^[A-D]$",
                    "description": "Insurer designation",
                },
                "policy_effective": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Effective date",
                },
                "policy_expiration": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Expiration date",
                },
                "limits": {
                    "type": "object",
                    "properties": {
                        "each_occurrence": {
                            "type": "string",
                            "description": "Each occurrence limit",
                        },
                        "general_aggregate": {
                            "type": "string",
                            "description": "General aggregate limit",
                        },
                        "products_completed_operations_aggregate": {
                            "type": "string",
                            "description": "Products/completed operations aggregate",
                        },
                        "personal_and_advertising_injury": {
                            "type": "string",
                            "description": "Personal & advertising injury limit",
                        },
                        "damage_to_rented_premises": {
                            "type": "string",
                            "description": "Damage to rented premises limit",
                        },
                        "medical_expenses": {
                            "type": "string",
                            "description": "Medical expenses limit",
                        },
                        "other_amount": {"type": "string", "description": "Other limit amount"},
                        "other_description": {
                            "type": "string",
                            "description": "Other limit description",
                        },
                    },
                    "required": [
                        "each_occurrence",
                        "general_aggregate",
                        "products_completed_operations_aggregate",
                        "personal_and_advertising_injury",
                        "damage_to_rented_premises",
                        "medical_expenses",
                        "other_amount",
                        "other_description",
                    ],
                },
                "occurrence": {"type": "boolean", "description": "Is Occur checked?"},
                "general_aggregate_limit_applies_per_policy": {
                    "type": "boolean",
                    "description": "Per policy application",
                },
                "general_aggregate_limit_applies_per_project": {
                    "type": "boolean",
                    "description": "Per project application",
                },
                "additional_insured": {
                    "type": "string",
                    "description": "Additional insured status",
                },
                "subrogation_waived": {
                    "type": "string",
                    "description": "Subrogation waived status",
                },
            },
            "required": [
                "coverage_indicator",
                "policy_number",
                "insurer_letter",
                "policy_effective",
                "policy_expiration",
                "limits",
                "occurrence",
                "general_aggregate_limit_applies_per_policy",
                "general_aggregate_limit_applies_per_project",
                "additional_insured",
                "subrogation_waived",
            ],
        },
        "automobile_liability": {
            "type": "object",
            "description": "Automobile Liability coverage",
            "properties": {
                "any_auto": {"type": "boolean", "description": "Any auto coverage"},
                "scheduled_autos": {"type": "boolean", "description": "Scheduled autos only"},
                "hired_autos_only": {"type": "boolean", "description": "Hired autos only"},
                "owned_autos_only": {"type": "boolean", "description": "Owned autos only"},
                "non_owned_autos_only": {"type": "boolean", "description": "Non-owned autos only"},
                "policy_number": {"type": "string", "description": "Policy number"},
                "insurer_letter": {
                    "type": "string",
                    "pattern": "^[A-D]$",
                    "description": "Insurer designation",
                },
                "policy_effective": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Effective date",
                },
                "policy_expiration": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Expiration date",
                },
                "limits_combined_single_limit": {
                    "type": "string",
                    "description": "Combined single limit",
                },
                "additional_insured": {
                    "type": "string",
                    "description": "Additional insured status",
                },
                "subrogation_waived": {
                    "type": "string",
                    "description": "Subrogation waived status",
                },
            },
            "required": [
                "any_auto",
                "scheduled_autos",
                "hired_autos_only",
                "owned_autos_only",
                "non_owned_autos_only",
                "policy_number",
                "insurer_letter",
                "policy_effective",
                "policy_expiration",
                "limits_combined_single_limit",
                "additional_insured",
                "subrogation_waived",
            ],
        },
        "workers_compensation_and_employers_liability": {
            "type": "object",
            "description": "Workers' Compensation and Employers' Liability coverage",
            "properties": {
                "policy_number": {"type": "string", "description": "Policy number"},
                "insurer_letter": {
                    "type": "string",
                    "pattern": "^[A-D]$",
                    "description": "Insurer designation",
                },
                "policy_effective": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Effective date",
                },
                "policy_expiration": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Expiration date",
                },
                "limits": {
                    "type": "object",
                    "properties": {
                        "per_statute": {
                            "type": "boolean",
                            "description": "Is per statute checked?",
                        },
                        "each_accident": {"type": "string", "description": "Each accident limit"},
                        "disease_policy_limit": {
                            "type": "string",
                            "description": "Disease policy limit",
                        },
                        "disease_each_employee": {
                            "type": "string",
                            "description": "Disease each employee limit",
                        },
                    },
                    "required": [
                        "per_statute",
                        "each_accident",
                        "disease_policy_limit",
                        "disease_each_employee",
                    ],
                },
                "exclusions": {"type": "string", "description": "Coverage exclusions: [Y/N]"},
            },
            "required": [
                "policy_number",
                "insurer_letter",
                "policy_effective",
                "policy_expiration",
                "limits",
                "exclusions",
            ],
        },
        "excess_or_umbrella_liability": {
            "type": "object",
            "description": "Excess or Umbrella Liability coverage",
            "properties": {
                "umbrella_liability": {
                    "type": "boolean",
                    "description": "Umbrella liability indicator",
                },
                "excess_liability": {
                    "type": "boolean",
                    "description": "Excess liability indicator",
                },
                "policy_number": {"type": "string", "description": "Policy number"},
                "insurer_letter": {
                    "type": "string",
                    "pattern": "^[A-D]$",
                    "description": "Insurer designation",
                },
                "policy_effective": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Effective date",
                },
                "policy_expiration": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Expiration date",
                },
                "limits": {
                    "type": "object",
                    "properties": {
                        "each_occurrence": {
                            "type": "string",
                            "description": "Each occurrence limit",
                        },
                        "aggregate": {"type": "string", "description": "Aggregate limit"},
                    },
                    "required": ["each_occurrence", "aggregate"],
                },
                "occurrence": {"type": "boolean", "description": "Is Occur checked?"},
                "retention": {"type": "string", "description": "Retention amount"},
                "deductible_or_retention_amount": {
                    "type": "string",
                    "description": "Deductible or retention amount",
                },
            },
            "required": [
                "umbrella_liability",
                "excess_liability",
                "policy_number",
                "insurer_letter",
                "policy_effective",
                "policy_expiration",
                "limits",
                "occurrence",
                "retention",
                "deductible_or_retention_amount",
            ],
        },
        "pollution_liability": {
            "type": "object",
            "description": "Pollution/Environmental Liability coverage",
            "properties": {
                "coverage_indicator": {
                    "type": "boolean",
                    "description": "Whether pollution liability coverage exists",
                },
                "coverage_type": {
                    "type": "string",
                    "description": "Type of pollution coverage (e.g., Contractors Pollution Liability)",
                },
                "policy_number": {"type": "string", "description": "Policy number"},
                "insurer_letter": {
                    "type": "string",
                    "pattern": "^[A-D]$",
                    "description": "Insurer designation",
                },
                "policy_effective": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Effective date",
                },
                "policy_expiration": {
                    "type": "string",
                    "pattern": "^\\d{1,2}/\\d{1,2}/\\d{4}$",
                    "description": "Expiration date",
                },
                "limits": {
                    "type": "object",
                    "properties": {
                        "aggregate": {"type": "string", "description": "Aggregate limit"},
                        "occurrence": {"type": "string", "description": "Per occurrence limit"},
                    },
                    "required": ["aggregate", "occurrence"],
                },
            },
            "required": [
                "coverage_indicator",
                "coverage_type",
                "policy_number",
                "insurer_letter",
                "policy_effective",
                "policy_expiration",
                "limits",
            ],
        },
    },
    "required": [
        "document_info",
        "insured",
        "producer",
        "certificate_holder",
        "insurers",
        "commercial_general_liability",
        "automobile_liability",
        "workers_compensation_and_employers_liability",
        "excess_or_umbrella_liability",
        "pollution_liability",
    ],
}


acord2 = {
    "type": "object",
    "properties": {
        "policyBeginDate": {
            "type": ["string", "null"],
            "description": "The date listed under the POLICY EFF section. Each date corresponds to the policy listed on the same row.",
        },
        "policyEndDate": {
            "type": ["string", "null"],
            "description": "The date listed under the POLICY EXP section. Each date corresponds to the policy listed on the same row.",
        },
        "aggregateLimit": {
            "type": ["number", "null"],
            "description": 'The dollar value listed in the 5th row labeled as "GENERAL AGGREGATE" under the LIMITS column (8th column of COVERAGES) which belongs to the COMMERCIAL GENERAL LIABILITY listed under TYPE OF INSURANCE',
        },
    },
    "required": ["policyBeginDate", "policyEndDate", "aggregateLimit"],
}


income_tax_return = {
    "type": "object",
    "title": "Kentucky_Individual_Income_Tax_Return_Form_740_(2025)",
    "$schema": "http://json-schema.org/draft-07/schema#",
    "required": ["form_information", "personal_information", "tax_calculation"],
    "properties": {
        "payments": {
            "type": "object",
            "properties": {
                "line_32_total_payments": {"type": "number", "default": 0},
                "line_31a_ky_tax_withheld": {"type": "number", "default": 0},
                "line_31d_entertainment_credit": {"type": "number", "default": 0},
                "line_31c_rehabilitation_credit": {"type": "number", "default": 0},
                "line_31b_estimated_tax_payments": {"type": "number", "default": 0},
                "line_31f_decontamination_credit": {"type": "number", "default": 0},
                "line_31e_development_area_credit": {"type": "number", "default": 0},
                "line_31g_pass_through_entity_credit": {"type": "number", "default": 0},
                "line_31h_amended_return_amount_paid": {"type": "number", "default": 0},
            },
        },
        "tax_calculation": {
            "type": "object",
            "properties": {
                "line_6_additions": {"$ref": "#/definitions/dualColumnAmount"},
                "line_10_deductions": {"$ref": "#/definitions/dualColumnAmount"},
                "line_5_federal_agi": {"$ref": "#/definitions/dualColumnAmount"},
                "line_13_other_taxes": {"$ref": "#/definitions/dualColumnAmount"},
                "line_8_subtractions": {"$ref": "#/definitions/dualColumnAmount"},
                "line_9_kentucky_agi": {"$ref": "#/definitions/dualColumnAmount"},
                "line_19_combined_tax": {"type": "number", "default": 0},
                "line_16_tax_after_itc": {"$ref": "#/definitions/dualColumnAmount"},
                "line_11_taxable_income": {"$ref": "#/definitions/dualColumnAmount"},
                "line_12_tax_computation": {"$ref": "#/definitions/dualColumnAmount"},
                "line_7_sum_of_lines_5_and_6": {"$ref": "#/definitions/dualColumnAmount"},
                "line_15_schedule_itc_credits": {"$ref": "#/definitions/dualColumnAmount"},
                "line_17_personal_tax_credits": {"$ref": "#/definitions/dualColumnAmount"},
                "line_14_total_tax_before_credits": {"$ref": "#/definitions/dualColumnAmount"},
                "line_18_tax_after_personal_credits": {"$ref": "#/definitions/dualColumnAmount"},
            },
        },
        "form_information": {
            "type": "object",
            "properties": {
                "form_name": {"type": "string", "const": "740"},
                "form_year": {"type": "integer", "const": 2025},
                "jurisdiction": {"type": "string", "const": "Kentucky"},
            },
        },
        "personal_information": {
            "type": "object",
            "required": ["taxpayer_ssn", "name", "mailing_address", "filing_status"],
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Last, First, Middle Initial for taxpayer and spouse.",
                },
                "is_amended": {"type": "boolean", "default": False},
                "spouse_ssn": {"type": "string", "pattern": "^[0-9]{3}-[0-9]{2}-[0-9]{4}$"},
                "taxpayer_ssn": {"type": "string", "pattern": "^[0-9]{3}-[0-9]{2}-[0-9]{4}$"},
                "filing_status": {
                    "enum": [
                        "single",
                        "married_filing_separately_on_combined_return",
                        "married_filing_joint_return",
                        "married_filing_separate_returns",
                    ],
                    "type": "string",
                },
                "deceased_spouse": {"type": "boolean", "default": False},
                "mailing_address": {
                    "type": "object",
                    "required": ["street", "city", "state", "zip_code"],
                    "properties": {
                        "city": {"type": "string"},
                        "state": {"type": "string", "maxLength": 2},
                        "street": {"type": "string"},
                        "zip_code": {"type": "string", "pattern": "^[0-9]{5}(?:-[0-9]{4})?$"},
                    },
                },
                "deceased_taxpayer": {"type": "boolean", "default": False},
                "political_party_fund": {
                    "type": "object",
                    "properties": {
                        "spouse_designation": {
                            "enum": ["democratic", "republican", "no_designation"],
                            "type": "string",
                        },
                        "taxpayer_designation": {
                            "enum": ["democratic", "republican", "no_designation"],
                            "type": "string",
                        },
                    },
                },
            },
        },
        "credits_and_liability": {
            "type": "object",
            "properties": {
                "line_20_family_size": {"enum": [1, 2, 3, 4], "type": "integer"},
                "line_27_kentucky_use_tax": {"type": "number", "default": 0},
                "line_28_total_tax_liability": {"type": "number", "default": 0},
                "line_26_income_tax_liability": {"type": "number", "default": 0},
                "line_21_family_size_tax_credit": {"type": "number", "default": 0},
                "line_22_tax_after_family_credit": {"type": "number", "default": 0},
                "line_23_education_tuition_credit": {"type": "number", "default": 0},
                "line_24_child_dependent_care_credit": {"type": "number", "default": 0},
            },
        },
        "tax_due_or_overpayment": {
            "type": "object",
            "properties": {
                "line_34b_interest": {"type": "number", "default": 0},
                "line_36_amount_you_owe": {"type": "number", "default": 0},
                "line_37_amount_overpaid": {"type": "number", "default": 0},
                "line_33_additional_tax_due": {"type": "number", "default": 0},
                "line_34d_late_filing_penalty": {"type": "number", "default": 0},
                "line_34c_late_payment_penalty": {"type": "number", "default": 0},
                "line_34a_estimated_tax_penalty": {"type": "number", "default": 0},
                "line_35_total_penalties_and_interest": {"type": "number", "default": 0},
            },
        },
        "refund_and_contributions": {
            "type": "object",
            "properties": {
                "fund_contributions": {
                    "type": "object",
                    "properties": {
                        "line_38j_casa_trust": {"type": "number", "default": 0},
                        "line_38g_special_olympics": {"type": "number", "default": 0},
                        "line_38i_rape_crisis_center": {"type": "number", "default": 0},
                        "line_38a_nature_and_wildlife": {"type": "number", "default": 0},
                        "line_38b_child_victims_trust": {"type": "number", "default": 0},
                        "line_38e_farms_to_food_banks": {"type": "number", "default": 0},
                        "line_38f_local_history_trust": {"type": "number", "default": 0},
                        "line_38c_veterans_program_trust": {"type": "number", "default": 0},
                        "line_38d_breast_cancer_research": {"type": "number", "default": 0},
                        "line_38k_ymca_youth_association": {"type": "number", "default": 0},
                        "line_38h_pediatric_cancer_research": {"type": "number", "default": 0},
                    },
                },
                "line_41_refund_amount": {"type": "number", "default": 0},
                "line_39_total_contributions": {"type": "number", "default": 0},
                "line_40_credit_forward_to_2026": {"type": "number", "default": 0},
            },
        },
    },
    "definitions": {
        "dualColumnAmount": {
            "type": "object",
            "required": ["spouse", "taxpayer_or_joint"],
            "properties": {
                "spouse": {
                    "type": "number",
                    "default": 0,
                    "description": "Column A: Spouse's amount.",
                },
                "taxpayer_or_joint": {
                    "type": "number",
                    "default": 0,
                    "description": "Column B: Your amount or the joint amount.",
                },
            },
            "description": "Represents a line item with separate amounts for Spouse (Column A) and Yourself/Joint (Column B).",
        }
    },
    "description": "A JSON schema for the 2025 Kentucky Individual Income Tax Return, Form 740.",
}


patterns_chunking_json_schema = {
    "description": "For each Property block, emit ONE record with a single Owner Interest and Distribution Interest. Run only on pages classified as Property Detail Page. Output rule: derive values only from within the block; omit any field that cannot be verified inside the block; do not guess or reuse values from other blocks; when optional fields are missing, do not emit null keys.",
    "properties": {
        "check": {
            "description": "Header at top of statement (optional).",
            "properties": {
                "check_amount": {
                    "description": "Amount after 'Check Amount', copy as printed.",
                    "type": ["string", "null"],
                },
                "check_date": {
                    "description": "String after 'Check Date'.",
                    "type": ["string", "null"],
                },
                "check_number": {
                    "description": "String after 'Check Number'. Keep leading zeros.",
                    "type": ["string", "null"],
                },
                "operator_name": {
                    "description": "Operator company name shown in the header.",
                    "type": ["string", "null"],
                },
                "owner_name": {
                    "description": "Owner name shown in the header.",
                    "type": ["string", "null"],
                },
            },
            "type": "object",
        },
        "wells": {
            "description": "Emit one item per Property block. Anchors (case-insensitive, line-anchored): start = (?im)^\\s*(\\|\\s*)*Property\\s*:, end = (?im)^\\s*(\\|\\s*)*Total\\s+Property\\b. Ignore other totals such as 'Total OIL', 'Total GAS', 'Total LNG ...' — they are not end anchors. A block begins at a line starting with 'Property:' and ends immediately BEFORE the next line starting with 'Total Property'. If 'Total Property' is missing, end the block just before the next 'Property:'. Anchor normalization: when locating anchors or building block_text, treat any sequence of '|' characters and surrounding spaces as a single space; when returning anchor lines, output normalized text with no '|'. Fragment policy: treat fragment boundaries as mechanical only. When a start anchor is found, open a block and build 'block_text' by concatenating the remainder of the current fragment (from the start line) plus all subsequent fragments until the end anchor appears; exclude the end-anchor line itself. If the next start anchor appears before an end anchor, close the block at the line above that new start. Always emit one record per start anchor. Within each block, first build 'block_text' (only the text strictly between the anchors). Derive all fields ONLY from 'block_text'. Read interests ONLY from the RIGHT 'Owner Share' subcolumns. Pair selection: consider ONLY lines where Type is a commodity (OIL WELL OIL|OIL|GAS WELL GAS|GAS WELL|CASINGHEAD GAS) or contains 'OVERRIDING ROYALTY' or 'ORRI'. Build candidate PAIRS (owner_interest, distribution_interest) from those lines. Choose the pair that appears on the MOST lines inside block_text (majority). If only a single qualifying line exists, accept that single pair. If multiple pairs tie and one occurs on a commodity line, choose that one. If still unresolved, leave both interest fields empty. Treat table gridlines as non-text: never output the '|' character; collapse repeated spaces; interpret '(1,234.56)' as a negative number.",
            "items": {
                "properties": {
                    "api_number": {
                        "description": "Digits after 'API'/'API#'/'Operator API#' if present; keep leading zeros.",
                        "type": ["string", "null"],
                    },
                    "county": {
                        "description": "Text after 'County:'.",
                        "type": ["string", "null"],
                    },
                    "distribution_interest": {
                        "description": "Distribution Interest for this property, derived ONLY from block_text. Must be the mate of the selected owner_interest from the same lines; if unresolved, leave empty.",
                        "type": ["string", "null"],
                    },
                    "end_anchor_line": {
                        "description": "Normalized 'Total Property' line used as the end anchor (no '|' characters; collapsed spaces).",
                        "maxLength": 200,
                        "pattern": "^[A-Za-z0-9 ,:#'()\\/\\-&]+$",
                        "type": ["string", "null"],
                    },
                    "interest_evidence": {
                        "description": "Diagnostics: one of {'majority','single','none'} indicating how the interest pair was determined.",
                        "type": ["string", "null"],
                    },
                    "owner_interest": {
                        "description": "Owner Interest for this property, derived ONLY from block_text. Extract from the RIGHT 'Owner Share' → 'Owner Interest' column on qualifying lines. Use the selected pair per the Pair selection rules; if unresolved, leave empty.",
                        "type": ["string", "null"],
                    },
                    "pair_count": {
                        "description": "Diagnostics: count of qualifying lines supporting the chosen pair (as a string).",
                        "type": ["string", "null"],
                    },
                    "property_or_lease_id": {
                        "description": "Text after 'Property:'.",
                        "type": ["string", "null"],
                    },
                    "section_twn_rng": {
                        "description": "Text after 'SECTION/TWN/RNG:' if present (e.g., '027/026S/030E').",
                        "type": ["string", "null"],
                    },
                    "start_anchor_line": {
                        "description": "Normalized 'Property:' line used as the start anchor (no '|' characters; collapsed spaces).",
                        "maxLength": 200,
                        "pattern": "^[A-Za-z0-9 ,:#'()\\/\\-&]+$",
                        "type": ["string", "null"],
                    },
                    "state": {
                        "description": "Text after 'State:' (code or full name as printed).",
                        "type": ["string", "null"],
                    },
                    "well_header_line": {
                        "description": "Copy exactly the printed header line after the Property ID, but DROP any stray gridline characters. Allowed punctuation: . , : # ( ) ' / - &. Example: 'PURE GOLD D FED #02, State: NM, County: EDDY'.",
                        "pattern": "^[A-Za-z0-9 .,:#'()\\/\\-&]+$",
                        "type": ["string", "null"],
                    },
                    "well_name": {
                        "description": "Exact contiguous substring of well_header_line up to (but not including) ' State:', ' County:', ' SECTION/TWN/RNG:', or ' API'. Do not add or replace characters. Trim extra spaces and trailing punctuation. Never include the '|' character.",
                        "pattern": "^[A-Za-z0-9 .#'()\\/\\-&]+$",
                        "type": ["string", "null"],
                    },
                },
                "required": ["property_or_lease_id", "well_name", "state", "county"],
                "type": "object",
            },
            "type": "array",
        },
    },
    "title": "RevenueStatementPropertyInterests",
    "type": "object",
}


class Address(BaseModel):
    street: Optional[str] = Field(None, description="Street address")
    city: Optional[str] = Field(None, description="City")
    state: Optional[str] = Field(None, description="State/Province code or name")
    zip_code: Optional[str] = Field(None, description="Postal code")


class BankTransaction(BaseModel):
    transaction_deposit: Optional[float] = Field(None, description="Deposit amount")
    transaction_deposit_date: Optional[date] = Field(None, description="Date of the deposit")
    transaction_deposit_description: Optional[str] = Field(
        None, description="Description of the deposit"
    )
    transaction_withdrawal: Optional[float] = Field(None, description="Withdrawal amount")
    transaction_withdrawal_date: Optional[date] = Field(None, description="Date of the withdrawal")
    transaction_withdrawal_description: Optional[str] = Field(
        None, description="Description of the withdrawal"
    )


class BankStatement(BaseModel):
    account_number: Optional[str] = Field(None, description="Bank account number")
    account_type: Optional[str] = Field(
        None, description="Type of the bank account (e.g. Checking/Savings)"
    )
    bank_address: Optional[Address] = Field(None, description="Address of the bank")
    bank_name: Optional[str] = Field(None, description="Name of the bank")
    client_address: Optional[Address] = Field(None, description="Address of the client")
    client_name: Optional[str] = Field(None, description="Name of the client")
    ending_balance: Optional[float] = Field(None, description="Ending balance for the period")
    starting_balance: Optional[float] = Field(None, description="Starting balance for the period")
    statement_date: Optional[date] = Field(None, description="Overall statement date if applicable")
    statement_start_date: Optional[date] = Field(
        None, description="Start date of the bank statement"
    )
    statement_end_date: Optional[date] = Field(None, description="End date of the bank statement")
    table_item: Optional[List[BankTransaction]] = Field(
        None, description="List of transactions in the statement"
    )
    others: Optional[Dict] = Field(None, description="Any other additional data from the statement")
