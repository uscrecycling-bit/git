import xml.etree.ElementTree as ET

from quant_lab import sec_smart_money as sm

F4 = """<ownershipDocument><reportingOwner><reportingOwnerId><rptOwnerName>Doe Jane</rptOwnerName></reportingOwnerId>
<reportingOwnerRelationship><officerTitle>CFO</officerTitle></reportingOwnerRelationship></reportingOwner>
<nonDerivativeTable><nonDerivativeTransaction><transactionDate><value>2026-11-20</value></transactionDate>
<transactionCoding><transactionCode>P</transactionCode></transactionCoding>
<transactionAmounts><transactionShares><value>1000</value></transactionShares>
<transactionPricePerShare><value>125.5</value></transactionPricePerShare></transactionAmounts></nonDerivativeTransaction>
</nonDerivativeTable></ownershipDocument>"""


def test_find_form4_fields():
    root = ET.fromstring(F4)
    tx = next(e for e in root.iter() if e.tag == "nonDerivativeTransaction")
    assert sm._find(tx, "transactionCode") == "P"
    assert sm._f(sm._find(tx, "transactionShares", "value")) == 1000
    assert sm._f(sm._find(tx, "transactionPricePerShare", "value")) == 125.5
    assert sm._find(tx, "transactionDate", "value") == "2026-11-20"


def test_13f_rows():
    x = """<informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
    <infoTable><nameOfIssuer>APPLE INC</nameOfIssuer><cusip>037833100</cusip><value>1000</value>
    <shrsOrPrnAmt><sshPrnamt>10</sshPrnamt></shrsOrPrnAmt></infoTable></informationTable>"""
    rows = sm._xml_rows(ET.fromstring(x), "infoTable")
    assert rows[0]["nameOfIssuer"] == "APPLE INC" and rows[0]["sshPrnamt"] == "10"
